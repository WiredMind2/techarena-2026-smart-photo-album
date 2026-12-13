"""Test the representative choice when both distinct caption styles are in training.

The normal whole-album fits see only one such style. Here, withhold complete
activity categories across the corpus before fitting either highlight model.
Supply true story boundaries to isolate the selector. Smaller test collections
also change its album-level cutoff. This diagnostic is not a submission score.
"""

import gc
from types import SimpleNamespace

import build24
import build25
import numpy as np
import pandas as pd
import train7
import train9
from stress20 import implementation
from threadpoolctl import threadpool_limits

from hunt_out.expressive import train_expressive

WEIGHTS = (1.0, 1.5, 2.5, 3.0)


def alternative_weight(weight):
    """Vary only the strength of the last comparison inside a chosen burst."""
    script = build25.source()
    term = "2.0 * evidence"
    assert script.count(term) == 1
    return implementation(
        SimpleNamespace(source=lambda: script.replace(term, f"{weight} * evidence"))
    )


def runs():
    albums = train7.albums()
    data, _ = train7.training_data(albums)
    pairs = [train9.inputs(a) for a in albums]
    # Vectors describe individual captions and have seen no labels. The
    # teacher, vocabulary and student are all fitted after taking the split.
    matrix = np.concatenate([train9.vectors(k, t) for k, t in pairs])
    texts = pd.concat([t for _, t in pairs], ignore_index=True)
    assert len(matrix) == len(data) == len(texts)
    target = data.unique & data.story.ne("Noise")
    categories = sorted(data.loc[target, "category"].unique())
    modules = {24: implementation(build24), 25: implementation(build25)}
    modules.update({w: alternative_weight(w) for w in WEIGHTS})
    rows = []
    for fold, held in enumerate(np.array_split(categories, 5)):
        test = data.category.isin(held)
        train = ~test & (~data.unique | data.story.ne("Noise"))
        training = data[train].reset_index(drop=True)
        assert training.loc[training.unique, "album"].nunique() == 2
        assert set(training.category).isdisjoint(held)
        model = {
            "expressive": train_expressive(training),
            "semantic": train9.fit_student(
                matrix[train.to_numpy()], texts[train].reset_index(drop=True), training
            ),
        }
        for i, group in data[test & target].groupby("album"):
            group = group.reset_index(drop=True)
            truth = group.key.to_numpy()
            # Only inference fields and story membership reach the selector.
            ids = group.story.to_numpy()
            photos = group.drop(columns=["story", "key", "category"])
            flags = {
                v: mod.rare_highlights(photos, ids, model) == "Y"
                for v, mod in modules.items()
            }
            assert len({v.sum() for v in flags.values()}) == 1
            assert not group.groupby("story").category.nunique().gt(1).any()
            for story, ix in group.groupby("story").indices.items():
                rows.append(
                    {
                        "fold": fold,
                        "album": i,
                        "story": story,
                        "true": truth[ix].sum(),
                        "picks": flags[24][ix].sum(),
                        "old": (flags[24][ix] & truth[ix]).sum(),
                        "new": (flags[25][ix] & truth[ix]).sum(),
                        "changed": (flags[24][ix] & ~flags[25][ix]).sum(),
                        **{
                            f"hits_{w}": (flags[w][ix] & truth[ix]).sum()
                            for w in WEIGHTS
                        },
                    }
                )
        print("Activity fold", fold + 1, "complete", flush=True)
        del model
        gc.collect()
    result = pd.DataFrame(rows)
    assert not result.duplicated(["album", "story"]).any()
    assert result.true.sum() == data.key[target].sum()
    return result


def summarize(d):
    for field in ["fold", "album"]:
        out = d.groupby(field)[["true", "picks", "old", "new", "changed"]].sum()
        out["before"] = 200 * out.old / (out.true + out.picks)
        out["after"] = 200 * out.new / (out.true + out.picks)
        print(out.round(4).to_string())
    print(
        "Stories won/tied/lost",
        int((d.new > d.old).sum()),
        int((d.new == d.old).sum()),
        int((d.new < d.old).sum()),
    )
    hits = ["old", "hits_1.0", "hits_1.5", "new", "hits_2.5", "hits_3.0"]
    print("Sensitivity of exact hits to the gesture weight")
    print(d.groupby("album")[hits].sum().to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        result = runs()
    result.to_csv(train7.ROOT / "eval_out" / "choice" / "activities25.csv", index=False)
    summarize(result)
