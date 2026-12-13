"""Compare saved album-held-out predictions and quantify remaining errors.

Run the reference and selected builders with --cv sorted and --cv rotated first.
Spacing uses Framing. Framing uses Occasions. Moments and Occasions use Consensus.
Variety and Consensus use Balance. Versions 16 and 17 use Adaptive.
Earlier versions use 13.
"""

import argparse

import build14
import build15
import build16
import build17
import build18
import build19
import build20
import build21
import build22
import build23
import compare13
import numpy as np
import pandas as pd
import train7


def highlight_losses(data, pred, count):
    """Attribute the album-mean Dice loss to disjoint sets of incorrect flags.

    Pair misses and extras only inside the same true and predicted story.
    Within each intersection, matching the earliest feasible pair first gives
    the largest number of substitutions less than 46 seconds apart.
    """
    denominator = count.groupby(data.album).sum()
    misses = data.loc[count == 1, ["album", "story", "key", "ts"]].copy()
    misses["predicted"] = pred.story_id
    rows = []
    for (album, story, guess), block in misses.groupby(["album", "story", "predicted"]):
        weight = 40.0 / (len(denominator) * denominator.at[album])
        if story == "Noise" or guess == "Noise":
            rows.append((album, weight * len(block), 0, 0, 0))
            continue
        a = block.ts[block.key].to_numpy()
        b = block.ts[~block.key].to_numpy()
        i = j = near = 0
        while i < len(a) and j < len(b):
            if abs(a[i] - b[j]) < 46:
                near += 1
                i += 1
                j += 1
            elif a[i] < b[j]:
                i += 1
            else:
                j += 1
        far = min(len(a), len(b)) - near
        unpaired = abs(len(a) - len(b))
        rows.append((album, 0, weight * 2 * near, weight * 2 * far, weight * unpaired))
    fields = ["album", "noise", "near", "far", "unpaired"]
    return (
        pd.DataFrame(rows, columns=fields)
        .groupby("album")
        .sum()
        .reindex(denominator.index, fill_value=0)
    )


def story_sensitivity(data, prev, pred, album):
    """Omit one reference story at a time from scoring, keeping the fits fixed."""
    mask = (data.album == album) & data.story.ne("Noise")
    labels = data.story[mask]

    def omit(frame):
        flags = frame.key_photo.eq("Y")
        count = data.key.astype(int) + flags.astype(int)
        hits = data.key & flags
        # Retain any false positives on Noise, which is not a story.
        total = data.album == album
        num = hits[total].sum() - hits[mask].groupby(labels).sum()
        den = count[total].sum() - count[mask].groupby(labels).sum()
        return 200 * num / den.replace(0, np.nan)

    change = omit(pred) - omit(prev)
    return change.min(), change.max()


def report(data, tag, version):
    out = train7.ROOT / "eval_out" / "choice"

    def scores(version):
        frame = pd.read_csv(out / f"scores{version}_{tag}.csv")
        assert frame.album.is_unique
        return frame.set_index("album").sort_index()

    reference = {23: 22, 22: 21, 21: 19, 20: 19, 19: 17, 18: 17, 17: 15, 16: 15}.get(
        version, 13
    )
    old = scores(reference)
    new = scores(version)
    assert old.fold.equals(new.fold)
    pred = pd.read_csv(out / f"pred{version}_{tag}.csv")
    prev = pd.read_csv(out / f"pred{reference}_{tag}.csv")
    variable = ["key_photo", "story_type"] if version in (20, 21) else ["key_photo"]
    assert pred.drop(columns=variable).equals(prev.drop(columns=variable))
    assert np.array_equal(pred.event_id, data.event_id)
    assert np.array_equal(pred.album_index, data.album)
    hits = data.key & pred.key_photo.eq("Y")
    count = data.key.astype(int) + pred.key_photo.eq("Y").astype(int)
    f1 = 2 * hits.groupby(data.album).sum() / count.groupby(data.album).sum()
    np.testing.assert_allclose(f1.to_numpy(), new.highlights.to_numpy())
    changed = prev.key_photo.ne(pred.key_photo)
    print(
        tag,
        "flags changed/fixed/lost",
        int(changed.sum()),
        int((changed & (count != 1)).sum()),
        int((changed & (count == 1)).sum()),
    )

    delta = 100 * (new.total - old.total)
    style = np.select(
        [data.unique, data.temp], ["distinct", "template"], default="repeated"
    )
    new["style"] = pd.Series(style).groupby(data.album).first()
    if version in (20, 21, 23):
        if version == 20:
            ordinary = style != "distinct"
            assert pred[ordinary].equals(prev[ordinary])
        ids = new.index[new["style"] == "distinct"]
        assert old.segmentation.equals(new.segmentation)
        detail = pd.DataFrame(
            {
                "old": 100 * old.total,
                "new": 100 * new.total,
                "type_gain": 30 * (new.story_type - old.story_type),
                "key_gain": 40 * (new.highlights - old.highlights),
                "old_hits": (data.key & prev.key_photo.eq("Y"))
                .groupby(data.album)
                .sum(),
                "hits": hits.groupby(data.album).sum(),
                "picks": pred.key_photo.eq("Y").groupby(data.album).sum(),
                "keys": data.key.groupby(data.album).sum(),
            }
        )
        print(tag, "distinct albums")
        print(detail.loc[ids].round(4).to_string())
        for album in ids:
            limits = story_sensitivity(data, prev, pred, album)
            print(
                "Dice gain omitting any one story", album, np.round(limits, 3).tolist()
            )
        print(
            "Mean gains by component",
            detail[["type_gain", "key_gain"]].mean().round(5).to_dict(),
        )
    loss = highlight_losses(data, pred, count)
    np.testing.assert_allclose(
        loss.sum(axis=1), (1 - new.highlights) * 40 / len(new), atol=1e-10
    )
    print(tag, "highlight points lost by style")
    print(loss.groupby(new["style"]).sum().round(4).to_string())
    print("Total", loss.sum().round(4).to_dict())
    new["gain"] = delta
    new["errors"] = (count == 1).groupby(data.album).sum()
    new["previous_errors"] = (
        (prev.key_photo.eq("Y") != data.key).groupby(data.album).sum()
    )
    new["missing_points"] = (1 - new.total) * 100 / len(new)
    print(tag, "fold gains", delta.groupby(new.fold).mean().round(4).to_list())
    print(
        "Album wins/ties/losses",
        int((delta > 0).sum()),
        int((delta == 0).sum()),
        int((delta < 0).sum()),
    )
    print(
        new.groupby("style")
        .agg(
            albums=("total", "size"),
            mean=("total", "mean"),
            gain=("gain", "mean"),
            previous_errors=("previous_errors", "sum"),
            errors=("errors", "sum"),
            gap=("missing_points", "sum"),
        )
        .round(5)
        .to_string()
    )
    print(
        "Remaining points",
        ((1 - new[["story_type", "segmentation", "highlights"]].mean()) * [30, 30, 40])
        .round(5)
        .to_dict(),
    )
    return pd.DataFrame(
        {
            "gain": delta,
            "score": 100 * new.total,
            "distinct": new["style"] == "distinct",
        }
    )


def sensitivity(runs):
    """Vary only the share of distinct titles, preserving the other style mix."""
    assert runs[0].distinct.equals(runs[1].distinct)
    baseline = pd.concat([r.score for r in runs], axis=1).mean(axis=1)
    distinct = runs[0].distinct
    other = baseline[~distinct].mean()
    rare = baseline[distinct].mean()
    print("Other albums / distinct titles", round(other, 4), round(rare, 4))
    print(
        "Reweighted totals by distinct-title share",
        {
            f"{pct}%": round(float(other + (rare - other) * pct / 100), 4)
            for pct in [0, 5, 10, 15, 20]
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    builders = {
        14: build14,
        15: build15,
        16: build16,
        17: build17,
        18: build18,
        19: build19,
        20: build20,
        21: build21,
        22: build22,
        23: build23,
    }
    parser.add_argument("--version", type=int, choices=builders, default=14)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    version = args.version
    if args.archive:
        compare13.archive(builders[version])
    albums = train7.albums()
    data, _ = train7.training_data(albums)
    data["event_id"] = np.concatenate([a.event_id for a in albums])
    # The runs reuse albums. Resample paired album means, never 80 independent rows.
    runs = [report(data, t, version) for t in ("sorted", "rotated")]
    sensitivity(runs)
    gain = np.mean([r.gain.to_numpy() for r in runs], axis=0)
    samples = np.random.default_rng(2026).choice(gain, size=(20000, len(gain))).mean(1)
    print(
        "Mean gain",
        round(float(gain.mean()), 4),
        "album bootstrap 2.5th and 97.5th percentiles",
        np.quantile(samples, [0.025, 0.975]).round(4).tolist(),
    )
