"""Local diagnostics for the album model. No serving artifacts are read or written."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import solution_pipeline as sp
from src.official_scorer import INPUT_COLUMNS

PREFIX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "


def load():
    cols = json.loads((ROOT / "data/dashboard/corpus.json").read_text(encoding="utf8"))
    # The exporter records k_pred per album. Recover each predicted story's
    # actual quota from the held-out picks instead, preserving the original k.
    d = pd.DataFrame({k: cols[k] for k in ("album", "fold", "i", "pred_story", "pred_key",
                                          "true_story", "key", "title", "gist")})
    del cols
    frames = []
    for f, path in enumerate(sorted((ROOT / "train").glob("*.txt"))):
        df = pd.read_csv(path, sep="\t")
        ref = d[d.album == path.stem]
        assert (ref.fold == f // 8).all() and np.array_equal(ref.i, np.arange(len(df)))
        assert np.array_equal(ref.key, df.key_photo == "Y")
        assert np.array_equal(ref.true_story, df.story_id)
        assert np.array_equal(ref.title, df.Caption.map(lambda c: sp.parse_caption(c)["<TITLE>"]))
        frames.append(df[INPUT_COLUMNS])
    df = pd.concat(frames, ignore_index=True)
    d["family"] = d.title.str.contains(PREFIX).groupby(d.album).transform("mean") > .1
    return d, df


def noise_features(album):
    assert list(album) == INPUT_COLUMNS
    ns, valid = sp._parse_timestamps(album.timestamp)
    assert valid.all() and (np.diff(ns) >= 0).all()
    title = album.Caption.map(lambda c: sp.parse_caption(c)["<TITLE>"])
    poi = album.POI.fillna("")
    lab = album.Labels.fillna("")
    features = [poi.map(poi.value_counts()), title.map(title.value_counts()),
                lab.map(lab.value_counts()), album.Caption.str.len()]
    for step in [1, -1, 3, -3]:
        other = np.clip(np.arange(len(album)) + step, 0, len(album) - 1)
        features.extend([np.log1p(abs(ns - ns[other]) / 1e9),
                         poi.eq(poi.shift(-step)), title.eq(title.shift(-step)),
                         lab.eq(lab.shift(-step)),
                         album.POI_cat.eq(album.POI_cat.shift(-step))])
    return np.column_stack(features).astype(float)


def choose(d, scores, *, oracle=False, suppress=True, groups=None):
    result = np.zeros(len(d), bool)
    sid = d.true_story if oracle else d.pred_story
    quota = (d.key if oracle else d.pred_key).to_numpy()
    titles = (d.title if groups is None else groups).to_numpy()
    for (_, story), ids in d.groupby(["album", sid], sort=False).indices.items():
        if story == "Noise":
            continue
        k = int(quota[ids].sum())
        if not k:
            continue
        if suppress:
            best = list(sp._pick_story_keys(ids.tolist(), titles, titles, scores, k))
        else:
            best = ids[np.argsort(-scores[ids], kind="stable")[:k]]
        result[best] = True
    return result


def dice(d, pick):
    by_album = d.album.to_numpy()
    hits = (d.key & pick).groupby(by_album).sum()
    denom = (d.key.astype(int) + np.asarray(pick, int)).groupby(by_album).sum()
    return 200 * hits / denom


def report(d, arms):
    out = pd.DataFrame({k: dice(d, pred) for k, pred in arms.items()})
    meta = d.groupby("album")[["family", "fold"]].first()
    for name, v in out.items():
        delta = v - out.iloc[:, 0]
        print(f"{name:18s} Dice {v.mean():6.2f}  paired {delta.mean():+6.2f} SE {delta.sem():.2f}"
              f"  wins {(delta > 0).sum():2d}  folds {delta.groupby(meta.fold).mean().round(2).tolist()}"
              f"  plain/template {v.groupby(meta.family).mean().round(2).tolist()}")
    return out


def screen(d, df):
    t0 = time.monotonic()
    noise = d.true_story.eq("Noise").to_numpy()
    y = d.key.to_numpy()
    text = np.array(sp.key_photo_texts(df.Caption, df.Labels), dtype=object)
    fold = d.fold.to_numpy()
    structure = np.vstack([noise_features(df.iloc[ids]) for ids in d.groupby("album").indices.values()])
    prob = {k: np.zeros(len(d)) for k in ("noise_text", "neighbors", "lr", "svc")}
    for f in np.unique(fold):
        test = fold == f
        train = ~test
        model = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15,
                    learning_rate=.08, l2_regularization=1, early_stopping=False, random_state=0)
        model.fit(structure[train], noise[train])
        prob["neighbors"][test] = model.predict_proba(structure[test])[:, 1]
        for target in ("noise", "rank"):
            fit = train if target == "noise" else train & ~noise
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            X = vec.fit_transform(text[fit])
            Xtest = vec.transform(text[test])
            lr = LogisticRegression(max_iter=2000, C=4, class_weight="balanced", random_state=0)
            if target == "noise":
                prob["noise_text"][test] = lr.fit(X, noise[fit]).predict_proba(Xtest)[:, 1]
            else:
                prob["lr"][test] = lr.fit(X, y[fit]).predict_proba(Xtest)[:, 1]
                svc = LinearSVC(C=1, class_weight="balanced", dual=True, max_iter=3000, random_state=0)
                prob["svc"][test] = svc.fit(X, y[fit]).decision_function(Xtest)
        print(f"fold {f} done after {time.monotonic()-t0:.1f}s", flush=True)
    for key, threshold in [("noise_text", .7), ("neighbors", .5)]:
        p = prob[key] >= threshold
        print(key, "AUC", round(roc_auc_score(noise, prob[key]), 6),
              "FP", (p & ~noise).sum(), "FN", (~p & noise).sum(), "key losses", (p & y).sum())
    np.savez(ROOT / "eval_out/review_scores.npz", **prob)
    print("Oracle stories and quotas, no suppression")
    report(d, {k: choose(d, prob[k], oracle=True, suppress=False) for k in ("lr", "svc")})
    print("Held-out predictions with per-story title suppression")
    report(d, {"exported pipeline": d.pred_key, **{k: choose(d, prob[k]) for k in ("lr", "svc")}})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        screen(*load())
