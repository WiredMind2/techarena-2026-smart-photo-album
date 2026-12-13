"""Stress-test only distinct-title highlight selection on frozen held-out stories.

Run the sorted and rotated checks for builds 19 and 20 first, or builds 22
and 23 with --spacing. Refit only the
two models needed by this selector, verify both predictions frame for frame,
then remove optional caption evidence. This is not a full-pipeline score.
"""

import argparse
import json
from types import ModuleType

import build19
import build20
import build22
import build23
import cv7
import numpy as np
import pandas as pd
import train7
import train9
from threadpoolctl import threadpool_limits

from hunt_out.expressive import train_expressive


def implementation(builder):
    module = ModuleType("held_out_selector")
    module.__file__ = str(
        train7.ROOT / "eval_out" / "no_deployed_pickles" / "solution_pipeline.py"
    )
    exec(compile(builder.source(), module.__file__, "exec"), vars(module))  # noqa: S102
    return module


def simplify(raw, mode):
    if mode == "original":
        return raw
    obj = json.loads(raw)
    if mode == "no_expression":
        for attrs in obj.get("<MAIN_ENTITY>", {}).values():
            if isinstance(attrs, dict):
                attrs.pop("facial_expression", None)
    elif mode == "title_gist":
        obj = {k: v for k, v in obj.items() if k in ("<TITLE>", "<GIST>")}
    return json.dumps(obj, ensure_ascii=False)


def measure(d, choices, truth, stories):
    hits = int(np.sum(choices & truth))
    dice = 200 * hits / (int(truth.sum()) + int(choices.sum()))
    x, scene, *_ = train7.serve.burst_features(d.assign(story=stories), 46)
    selected = pd.Series(choices, index=d.index).loc[x.index].groupby(scene).any()
    keys = pd.Series(truth, index=d.index).loc[x.index].groupby(scene).any()
    covered = int((keys & selected).sum())
    return {
        "dice": dice,
        "hits": hits,
        "picks": int(choices.sum()),
        "key_bursts": int(keys.sum()),
        "missed_bursts": int(keys.sum()) - covered,
        "wrong_frame": covered - hits,
    }


def stress(tag, albums, distinct, selectors, versions):
    out = train7.ROOT / "eval_out" / "choice"
    first, second = versions
    folds = pd.read_csv(out / f"scores{first}_{tag}.csv").set_index("album").fold
    assert folds.sort_index().equals(
        pd.read_csv(out / f"scores{second}_{tag}.csv")
        .set_index("album")
        .fold.sort_index()
    )
    saved = [pd.read_csv(out / f"pred{v}_{tag}.csv") for v in versions]
    assert saved[0].story_id.equals(saved[1].story_id)
    rows = []
    for index in distinct:
        train = [a for i, a in enumerate(albums) if folds.at[i] != folds.at[index]]
        data, suffixes = train7.training_data(train)
        model = {
            "expressive": train_expressive(data),
            "semantic": train9.distill(train, data),
        }
        assert model["expressive"] is not None
        album = albums[index]
        expected = [p[p.album_index == index] for p in saved]
        assert all(np.array_equal(p.event_id, album.event_id) for p in expected)
        stories = expected[0].story_id.to_numpy()
        truth = album.key_photo.eq("Y").to_numpy()
        frame = album[cv7.INPUT_COLUMNS].copy()
        ts, valid = train7.sp._parse_timestamps(frame.timestamp)
        assert valid.all() and (np.diff(ts) > 0).all()
        cols = train7.sp.resolve_columns(frame)
        for mode in ("original", "no_expression", "title_gist"):
            frame["Caption"] = album.Caption.map(lambda s, mode=mode: simplify(s, mode))
            d = selectors[0].photo_context(frame, cols, ts * 1e-9, suffixes)
            for version, module, pred in zip(versions, selectors, expected):
                flags = module.rare_highlights(d, stories, model)
                if mode == "original":
                    assert np.array_equal(flags, pred.key_photo)
                rows.append(
                    dict(
                        split=tag,
                        album=index,
                        version=version,
                        mode=mode,
                        **measure(d, flags == "Y", truth, stories),
                    )
                )
        print(tag, index, "both original selectors reproduced", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spacing", action="store_true")
    args = parser.parse_args()
    builders = (
        {22: build22, 23: build23} if args.spacing else {19: build19, 20: build20}
    )
    albums = train7.albums()
    data, _ = train7.training_data(albums)
    distinct = data.album[data.unique].unique()
    selectors = [implementation(builder) for builder in builders.values()]
    stats = pd.concat(
        [
            stress(tag, albums, distinct, selectors, tuple(builders))
            for tag in ("sorted", "rotated")
        ]
    )
    print(
        stats[stats["mode"] == "original"]
        .groupby(["split", "version"])[
            ["hits", "picks", "key_bursts", "missed_bursts", "wrong_frame"]
        ]
        .sum()
        .to_string()
    )
    print("Mean held-out highlight Dice on the distinct albums")
    print(stats.groupby(["mode", "version"]).dice.mean().unstack().round(4).to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
