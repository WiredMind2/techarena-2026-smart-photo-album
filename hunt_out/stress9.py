"""Mix two caption styles in a single album. Reuse out-of-fold base predictions.

Each pair comes from one held-out fold. The two albums retain their timestamps
relative to their own start, and their story ids are disjoint. Only the context
stage sees the joint input. Quality on these artificial albums
is a sensitivity check, not a server estimate.
"""

import sys

import numpy as np
import pandas as pd
import train7
from train7 import ROOT
from train_choice import variants

from hunt_out import serving7, serving8, serving9

sys.path.insert(0, str(ROOT / "kit_dl"))
from local_score import segmentation


def together(pairs):
    joined = []
    base = []
    true = []
    for z, (a, gold, ids) in enumerate(pairs):
        part = a.copy()
        if joined:
            part["ts"] = part.ts - part.ts.iloc[0] + joined[-1].ts.iloc[-1] + 8 * 3600
        joined.append(part)
        base.extend([f"{z}_{s}" if s != "Noise" else s for s in ids])
        true.extend([f"{z}_{s}" if s != "Noise" else s for s in gold])
    q = pd.concat(joined, ignore_index=True)
    q["album"] = 0
    q["temp"] = q["var"].mean() > 0.10
    q["unique"] = not q.temp.any() and q.title.nunique() > 0.6 * len(q)
    return q, np.array(true), np.array(base)


def run():
    albums = train7.albums()
    paths = sorted((ROOT / "train").glob("*.txt"))
    d, _ = train7.training_data(albums)
    results = []
    for f, idx in enumerate(np.array_split(np.arange(len(albums)), 5)):
        train = d[~d.album.isin(idx)].copy()
        suffixes = variants(train)
        train["var"] = train.gist.str.rsplit(", ", n=1).str[-1].isin(suffixes)
        train["temp"] = train.groupby("album")["var"].transform("mean") > 0.1
        loc = (
            train[train.temp & train.story.ne("Noise")]
            .groupby("loc")
            .category.agg(["first", "size", "nunique"])
        )
        places = loc.loc[loc["size"].ge(20) & loc["nunique"].eq(1), "first"].to_dict()
        model = {"places": places, "suffixes": suffixes}
        ref = pd.read_csv(ROOT / f"eval_out/review_ref_{f}.csv")
        groups = [[], []]
        for i in idx:
            album = albums[i]
            base = (
                ref[ref.album == paths[i].stem]
                .set_index("event_id")
                .loc[album.event_id, "story_id"]
                .to_numpy()
            )
            sec, valid = train7.sp._parse_timestamps(album.timestamp)
            assert valid.all()
            x = serving7.photo_context(
                album, train7.sp.resolve_columns(album), sec * 1e-9, suffixes
            )
            groups[int(x.temp.iat[0])].append((x, album.story_id.to_numpy(), base))
            assert serving9.mixed_sections(x) is None
        if not all(groups):
            continue
        for a, b in zip(*groups):
            for case in [(a, b), (b, a)]:
                x, truth, ids = together(case)
                out = {"fold": f, "rows": len(x)}
                mask = serving9.mixed_sections(x)
                out["detected"] = int(mask is not None)
                for label, variant in (
                    ("context", serving7),
                    ("coverage", serving8),
                    ("mixed", serving9),
                ):
                    current = x.copy()
                    pred = variant.context_groups(current, ids, model)
                    out[label] = 100 * segmentation(truth, pred)
                    expected = np.concatenate([c[0].temp.to_numpy() for c in case])
                    out[label + "_routing"] = (
                        100 * (current.temp.to_numpy() == expected).mean()
                    )
                results.append(out)
    stats = pd.DataFrame(results)
    print("unchanged albums routed as mixed: 0/40")
    print("pairs in both orders", len(stats), "detected", stats.detected.sum())
    print(stats.iloc[:, 3:].mean().round(3).to_dict())
    out = ROOT / "eval_out" / "choice"
    out.mkdir(exist_ok=True, parents=True)
    stats.to_csv(out / "stress9.csv", index=False)


if __name__ == "__main__":
    run()
