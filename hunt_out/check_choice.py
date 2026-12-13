"""Paired official rescoring. Rerank held-out stories without changing the other outputs."""
from __future__ import annotations

import argparse
import pickle

import numpy as np
import pandas as pd

from train_choice import OUT, ROOT, data, features, fingerprint, lexical_matrix, runs
from serving import scene_keys
from src.official_scorer import score_album


def read_model(label, train):
    with (OUT / f"model_{label}.pkl").open("rb") as f:
        logged = pickle.load(f)
    assert logged["training_hash"] == fingerprint(train)
    assert set(logged["used"]).issubset(set(train.album))
    return logged["model"]


def reference(d):
    baseline = pd.concat([pd.read_csv(ROOT / f"eval_out/review_ref_{i}.csv")
                          for i in range(5)], ignore_index=True)
    for key in ("album", "fold", "event_id"):
        assert np.array_equal(d[key], baseline[key])
    return baseline


def pick(test, groups, scores):
    """Independent vectorized reference for the standalone selector."""
    fields = ["album", "pred_story"]
    candidates = test.assign(group=groups, score=scores)
    quotas = candidates.groupby(fields).pred_key.transform("sum")
    candidates = candidates[candidates.pred_story != "Noise"].sort_values(
        "score", ascending=False, kind="stable")
    best = candidates.drop_duplicates("group").drop_duplicates(fields + ["title"])
    winners = best[best.groupby(fields).cumcount() < quotas.loc[best.index]]
    return test.index.isin(winners.index)


def compare(d, baseline, rotated=False, include_unique=False):
    fold = d.fold
    if rotated:
        fold = ((pd.factorize(d.album, sort=True)[0] + 4) % 40) // 8
    rows = []
    for f in range(5):
        held = fold == f
        label = f"rotated_{f}" if rotated else (f"unfiltered_{f}" if include_unique else f)
        model = read_model(label, d[~held])
        words, _, phrases, coef, suffixes = model
        test = d.loc[held, ["album", "title", "gist"]].copy()
        test["pred_story"] = baseline.story_id[held]
        test["pred_key"] = baseline.key_photo[held].eq("Y")
        groups = runs(test, test.pred_story, suffixes)
        pos = features(test, test.pred_story, groups)
        lex, _, _ = lexical_matrix(test, list(words), list(phrases))
        scores = lex @ np.array([*words.values(), *phrases.values()]) + pos @ coef
        expected = pick(test, groups.to_numpy(), scores)
        for name, ids in test.groupby("album").indices.items():
            sub = test.iloc[ids]
            base = baseline.loc[sub.index].copy()
            original = pd.read_csv(ROOT / f"train/{name}.txt", sep="\t")
            assert np.array_equal(original.event_id, base.event_id)
            story_ids = base.story_id.to_numpy()
            counts = sub.groupby("pred_story").pred_key.sum().astype(int).to_dict()
            flags, actual = scene_keys(sub.title.tolist(), sub.gist.tolist(), story_ids, counts, model)
            keep = story_ids != "Noise"
            np.testing.assert_allclose(actual[keep], scores[ids][keep], rtol=0, atol=1e-10)
            np.testing.assert_array_equal(flags == "Y", expected[ids])
            pred = base.assign(key_photo=flags)
            a = score_album(base, original)
            b = score_album(pred, original)
            assert a["story_type"] == b["story_type"] and a["segmentation"] == b["segmentation"]
            rows.append({"album": name, "fold": f, "type": a["story_type"] * 100,
                         "segmentation": a["segmentation"] * 100,
                         "old_hl": a["highlights"] * 100, "new_hl": b["highlights"] * 100,
                         "old": a["total"] * 100, "new": b["total"] * 100,
                         "delta": (b["total"] - a["total"]) * 100,
                         "changed": int((flags != base.key_photo).sum())})
    stats = pd.DataFrame(rows)
    assert len(stats) == stats.album.nunique() == 40
    tag = "rotation" if rotated else ("unfiltered" if include_unique else "paired")
    stats.to_csv(OUT / f"{tag}.csv", index=False)
    print(tag, stats.groupby("fold")[["old_hl", "new_hl", "old", "new", "delta"]].mean().round(3))
    print(stats.mean(numeric_only=True).round(3).to_dict())
    print("wins", int((stats.delta > 0).sum()), "paired SE", round(stats.delta.sem(), 3),
          "range", round(stats.delta.min(), 3), round(stats.delta.max(), 3))
    print("weakest albums\n", stats.nsmallest(4, "delta").round(2).to_string(index=False))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rotate", action="store_true")
    mode.add_argument("--include-unique", action="store_true")
    opts = parser.parse_args()
    d = data()
    compare(d, reference(d), opts.rotate, opts.include_unique)
