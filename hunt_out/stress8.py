"""Sensitivity of grouping to optional caption fields, holding the first grouping fixed.

Run hunt_out/baseline.py first to create the five reference prediction files.
These are simulations, not estimates of how often the changes occur.
"""

import sys

import numpy as np
import pandas as pd
import train7
from train7 import ROOT
from train_choice import variants

from hunt_out import serving7, serving8

sys.path.insert(0, str(ROOT / "kit_dl"))
from local_score import segmentation


def perturbed(d, kind):
    x = d.copy()
    if kind == "time":
        x["ts"] = x.ts.iat[0] + 1.75 * (x.ts - x.ts.iat[0])
    if kind == "missing":
        x.loc[np.random.default_rng(4).random(len(x)) < 0.1, "loc"] = ""
    if kind == "venue":
        x.loc[
            x["loc"].isin(["museum gallery", "concert venue", "cycle path"]), "loc"
        ] = "event space"
    if kind == "lower":
        x["gist"] = x.gist.str.replace(
            r"^<[^>]+>[A-Z]",
            lambda m: m.group(0)[:-1] + m.group(0)[-1].lower(),
            regex=True,
        )
    if kind == "suffix":
        # Preserve the wording and change terminal punctuation on camera variations.
        x.loc[x["var"], "gist"] = x.loc[x["var"], "gist"].str.rstrip(".") + "!"
    return x


def run():
    paths = sorted((ROOT / "train").glob("*.txt"))
    albums = train7.albums()
    d, _ = train7.training_data(albums)
    # Remove any fields that would not be available at inference.
    inputs = d.drop(columns=["key", "category", "story"])
    results = []
    for f, indices in enumerate(np.array_split(np.arange(len(albums)), 5)):
        train = d[~d.album.isin(indices)].copy()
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
        for i in indices:
            album = albums[i]
            original = ref[ref.album == paths[i].stem].set_index("event_id")
            assert len(original) == len(album) and original.index.is_unique
            base = original.loc[album.event_id, "story_id"].to_numpy()
            a = inputs[inputs.album == i].reset_index(drop=True)
            style = (
                "template"
                if a.temp.iat[0]
                else "distinct"
                if a.unique.iat[0]
                else "plain"
            )
            for kind in ["clean", "time", "missing", "venue", "lower", "suffix"]:
                x = perturbed(a, kind)
                x["var"] = x.gist.str.rsplit(", ", n=1).str[-1].isin(suffixes)
                x["temp"] = x["var"].mean() > 0.1
                x["unique"] = not x.temp.iat[0] and x.title.nunique() > 0.6 * len(x)
                row = {"style": style, "kind": kind, "album": i}
                for name, module in (("before", serving7), ("after", serving8)):
                    ids = module.context_groups(x.copy(), base, model)
                    row[name] = 100 * segmentation(album.story_id.to_numpy(), ids)
                results.append(row)
    s = pd.DataFrame(results)
    out = ROOT / "eval_out" / "choice"
    out.mkdir(parents=True, exist_ok=True)
    s.to_csv(out / "stress8.csv", index=False)
    print(
        s.groupby(["kind", "style"])[["before", "after"]]
        .mean()
        .unstack()
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    run()
