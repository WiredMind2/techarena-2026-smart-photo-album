"""Audit the two recent scored submissions and the new local candidates.

These scenarios reuse the same development albums. They do not estimate the
hidden style mix or assign a probability of reaching a leaderboard target.
"""

import numpy as np
import pandas as pd
import train7

OUT = train7.ROOT / "eval_out" / "choice"
VERSIONS = {7: "context", 15: "adaptive", 21: "occasions", 22: "framing", 23: "spacing"}
SERVER = {"context": 92.4, "adaptive": 93.8}


def compare(data, tag):
    totals = {}
    folds = None
    base = None
    predictions = {}
    for version, name in VERSIONS.items():
        scores = (
            pd.read_csv(OUT / f"scores{version}_{tag}.csv")
            .set_index("album")
            .sort_index()
        )
        assert scores.index.equals(pd.RangeIndex(data.album.nunique()))
        assert scores.notna().all().all()
        if folds is None:
            folds = scores.fold
        else:
            pd.testing.assert_series_equal(folds, scores.fold)
        totals[name] = scores.total * 100
        if version >= 21:
            p = pd.read_csv(OUT / f"pred{version}_{tag}.csv")
            assert np.array_equal(p.album_index, data.album)
            assert np.array_equal(p.event_id, data.event_id)
            if base is not None:
                pd.testing.assert_frame_equal(p.drop(columns="key_photo"), base)
            else:
                base = p.drop(columns="key_photo")
            flags = p.key_photo.eq("Y")
            n = flags.astype(int) + data.key.astype(int)
            dice = (
                2
                * (flags & data.key).groupby(data.album).sum()
                / n.groupby(data.album).sum()
            )
            np.testing.assert_allclose(dice, scores.highlights)
            predictions[name] = flags
    frame = pd.DataFrame(totals)
    before = predictions["occasions"]
    after = predictions["spacing"]
    delta = frame.spacing - frame.occasions
    print(
        tag,
        "vs Occasions, wins/ties/losses",
        int((delta > 0).sum()),
        int((delta == 0).sum()),
        int((delta < 0).sum()),
    )
    print("Fold gains", delta.groupby(folds).mean().round(4).tolist())
    for label, mask in (("ordinary", ~data.unique), ("distinct", data.unique)):
        changed = mask & (before != after)
        print(
            label,
            "fixed/lost",
            int((changed & after.eq(data.key)).sum()),
            int((changed & before.eq(data.key)).sum()),
        )
    return frame


def report(scores, family):
    print("Development mean", scores.mean().round(4).to_dict())
    print("By caption style")
    print(scores.groupby(family).mean().round(4).to_string())
    for name in ("adaptive", "occasions", "framing"):
        show_change(name, scores.spacing - scores[name])
    diffs = scores.spacing - scores.occasions
    rng = np.random.default_rng(2026)
    draws = rng.choice(diffs.to_numpy(), (20000, len(diffs))).mean(axis=1)
    print(
        "Spacing minus Occasions",
        round(diffs.mean(), 4),
        "album bootstrap percentiles",
        np.quantile(draws, [0.025, 0.975]).round(4).tolist(),
    )

    average = scores.mean()
    for model, server in SERVER.items():
        gap = average[model] - server
        print(
            model, "gap", round(gap, 4), "if repeated", round(average.spacing - gap, 4)
        )
    print(
        "If the two gaps average out",
        round(average.spacing - (average[list(SERVER)] - pd.Series(SERVER)).mean(), 4),
    )
    regular = scores.spacing[family != "distinct"].mean()
    rare = scores.spacing[family == "distinct"].mean()
    print("Ordinary / distinct", round(regular, 4), round(rare, 4))
    scenarios = {
        f"{k}%": round(float(regular + (rare - regular) * k / 100), 4)
        for k in [5, 10, 15, 20, 25]
    }
    print("Fixed performance within style", scenarios)
    print(
        "Distinct score needed at 20% for 96.3", round((96.3 - 0.8 * regular) / 0.2, 4)
    )
    fraction = (family == "distinct").mean()
    latest_target = 96.3 + average.adaptive - SERVER["adaptive"]
    print("Local target if Adaptive gap repeats", round(latest_target, 4))
    print(
        "Local ceiling if all ordinary albums were perfect",
        round(100 * (1 - fraction) + rare * fraction, 4),
    )
    if rare < 96.3 < regular:
        print(
            "Break-even distinct share for 96.3 in that scenario",
            round(100 * (regular - 96.3) / (regular - rare), 2),
            "%",
        )


def show_change(name, diff):
    print(
        name,
        "gain",
        round(diff.mean(), 4),
        "wins/ties/losses",
        int((diff > 1e-8).sum()),
        int((diff.abs() <= 1e-8).sum()),
        int((diff < -1e-8).sum()),
    )


def blocked():
    for grouping in ("size", "quarter", "paired"):
        files = [OUT / f"blocked{version}_{grouping}.csv" for version in (21, 22, 23)]
        if not all(path.is_file() for path in files):
            print("Missing saved comparisons for", grouping)
            continue
        table = pd.concat(
            [pd.read_csv(path).set_index(["album", "fold"]) for path in files], axis=1
        )
        assert table.index.is_unique and table.notna().all().all()
        print(grouping, len(table), table.mean().round(4).to_dict())
        show_change("vs Occasions", table.spacing - table.occasions)


if __name__ == "__main__":
    albums = train7.albums()
    data, _ = train7.training_data(albums)
    data["event_id"] = np.concatenate([a.event_id for a in albums])
    styles = np.select([data.unique, data.temp], ["distinct", "template"], "plain")
    family = pd.Series(styles, name="style").groupby(data.album).first()
    # Both runs contain the same albums. Give each album a single vote.
    a, b = [compare(data, split) for split in ("sorted", "rotated")]
    report((a + b) / 2, family)
    blocked()
