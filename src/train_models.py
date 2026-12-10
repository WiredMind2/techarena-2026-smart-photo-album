"""Fit submission artifacts from labelled albums (kit train TSVs or synthetic).

Writes to ``pipeline_data/``:
    type_vectorizer.pkl  tf-idf over pooled story captions
    type_model.pkl       LogisticRegression over the vectorizer
    count_model.pkl      keys-per-story regression on [size, log1p size]
    key_ranker.pkl       HistGradientBoosting key-photo ranker
    type_prior.json      global majority story type (heuristic fallback)

KIT: label-column names and the 19-category vocabulary are confirmed when
the starter kit lands; candidates below cover the plausible spellings.

Feature contracts (US-005):
- key ranker: TfidfVectorizer (saved as key_vectorizer.pkl) over
  ``solution_pipeline.key_photo_texts`` — one text per photo; the LR ranker
  (key_ranker.pkl) maps it to P(key).  Serving side builds identical texts.
- count model: single feature [log1p(size)] — mirrored in
  ``solution_pipeline._story_key_counts``.
Captions are NaN-safe strings on both sides (``_safe_str``).
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import PoissonRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solution_pipeline import (  # noqa: E402
    parse_caption,
    resolve_columns,
    _parse_timestamps,
    _safe_str,
    caption_feature_text,
    key_photo_texts,
    NOISE_ID,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_OUT = ROOT / "pipeline_data"

LABEL_CANDIDATES = {
    "story_id": ("story_id", "story", "story set", "storyset", "event story"),
    "story_type": ("story_type", "story type", "type", "category"),
    "key_photo": ("key_photo", "key photo", "highlight", "key photos", "key moment"),
}

EXPECTED_N_CATEGORIES = 19  # KIT: verify against real vocabulary


def resolve_labels(df: pd.DataFrame) -> dict[str, str]:
    normalized = {" ".join(str(c).strip().lower().split()): c for c in df.columns}
    mapping = {}
    for role, candidates in LABEL_CANDIDATES.items():
        for cand in candidates:
            if cand in normalized:
                mapping[role] = normalized[cand]
                break
    missing = [r for r in LABEL_CANDIDATES if r not in mapping]
    if missing:
        raise ValueError(f"label columns not found: {missing}; have {list(df.columns)}")
    return mapping


def load_albums(train_dir: Path) -> list[pd.DataFrame]:
    paths = sorted(train_dir.glob("*.txt"))
    if not paths:
        raise FileNotFoundError(f"no *.txt albums under {train_dir}")
    return [pd.read_csv(p, sep="\t") for p in paths]


def fit_type_model(albums: list[pd.DataFrame]):
    pooled: list[str] = []
    labels_y: list[str] = []
    for df in albums:
        cols = resolve_columns(df)
        labels = resolve_labels(df)
        tmp = df.reset_index(drop=True)
        for sid, grp in tmp.groupby(labels["story_id"], sort=False):
            if sid == NOISE_ID:
                continue
            pooled.append(
                " ".join(caption_feature_text(v) for v in grp[cols["caption"]])
            )
            labels_y.append(str(grp[labels["story_type"]].iloc[0]))

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X = vec.fit_transform(pooled)
    clf = LogisticRegression(max_iter=2000, C=4.0)
    clf.fit(X, labels_y)
    prior = Counter(labels_y).most_common(1)[0][0]
    return vec, clf, prior


def fit_count_model(albums: list[pd.DataFrame], noise_vectorizer=None,
                    noise_model=None):
    """Per-story key-count model: HGB-Poisson on 6 per-story features
    (adopted 2026-12-10: the Lane D HGB probe captured the count-only
    ceiling; the single-feature Poisson was measured under-bar).

    Feature contract (serving side ``solution_pipeline._story_key_counts``
    must build the SAME rows in the same order):
      [log1p(size), distinct POI count, log1p(duration s),
       story-type hashed ordinal, mean P(noise), distinct title-cluster count]
    """
    import hashlib

    rows, ys = [], []
    for df in albums:
        cols = resolve_columns(df)
        labels = resolve_labels(df)
        tmp = df.reset_index(drop=True)
        ts_ns, valid = _parse_timestamps(tmp[cols["timestamp"]])
        sub_labels = ([_safe_str(v) for v in tmp[cols["labels"]].tolist()]
                      if "labels" in cols else None)
        if noise_vectorizer is not None and noise_model is not None:
            try:
                noise_proba = noise_model.predict_proba(noise_vectorizer.transform(
                    key_photo_texts(tmp[cols["caption"]].tolist(), sub_labels)))[:, 1]
            except Exception:
                noise_proba = np.zeros(len(tmp))
        else:
            noise_proba = np.zeros(len(tmp))
        caps = [parse_caption(c) if isinstance(c, str) else {}
                for c in tmp[cols["caption"]].tolist()]
        titles = [str(c.get("<TITLE>", "")) for c in caps]
        poi = tmp[cols["poi"]].tolist() if "poi" in cols else [""] * len(tmp)
        for sid, grp in tmp.groupby(labels["story_id"], sort=False):
            if sid == NOISE_ID:
                continue
            idx = grp.index.to_numpy()
            size = len(idx)
            poi_n = len({_safe_str(poi[j]) for j in idx} - {""})
            vts = [int(ts_ns[j]) for j in idx if valid[j]]
            dur = (max(vts) - min(vts)) / 1e9 if len(vts) >= 2 else 0.0
            t_ord = int(hashlib.md5(
                _safe_str(grp[labels["story_type"]].iloc[0]).lower().encode()
            ).hexdigest(), 16) % 19
            n_titles = len({titles[j] for j in idx} - {""})
            rows.append([
                np.log1p(size),
                float(poi_n),
                np.log1p(max(dur, 0.0)),
                float(t_ord),
                float(np.mean(noise_proba[idx])),
                float(n_titles),
            ])
            ys.append(int((grp[labels["key_photo"]] == "Y").sum()))
    X = np.array(rows, dtype=float)
    y = np.array(ys, dtype=float)
    from sklearn.ensemble import HistGradientBoostingRegressor
    reg = HistGradientBoostingRegressor(
        loss="poisson", max_depth=3, learning_rate=0.05, max_iter=200,
        min_samples_leaf=50, l2_regularization=1.0, early_stopping=False,
        random_state=0)
    reg.fit(X, y)
    return reg


def _story_context_texts(sub_df: pd.DataFrame, cols: dict, texts: list[str]) -> list[str]:
    """Append | PREV title | NEXT title within each true story (training-side
    twin of ``solution_pipeline._add_story_context``)."""
    from solution_pipeline import parse_caption

    titles = [str(parse_caption(c).get("<TITLE>", "")) if isinstance(c, str) else ""
              for c in sub_df[cols["caption"]]]
    story = sub_df["story_id"].to_numpy(str) if "story_id" in sub_df.columns else None
    out = list(texts)
    m = len(texts)
    for j in range(m):
        prev_t = titles[j - 1] if j > 0 and story is not None and story[j - 1] == story[j] else ""
        next_t = titles[j + 1] if j + 1 < m and story is not None and story[j + 1] == story[j] else ""
        out[j] = f"{texts[j]} | PREV {prev_t} | NEXT {next_t}"
    return out


def fit_key_ranker(albums: list[pd.DataFrame], c: float = 4.0, min_df: int = 2,
                   class_weight: str | None = "balanced", context: bool = False):
    """Per-photo text model: TF-IDF over key_photo_texts + LogisticRegression.

    Returns (vectorizer, ranker) — both are shipped (key_vectorizer.pkl,
    key_ranker.pkl); the serving side transforms with the same texts.
    ``c``/``min_df`` are the regularization knobs swept in ``src/ranker_sweep.py``.
    ``context=True`` builds the story-context texts (prev/next titles) that
    the serving side builds under ``DEFAULTS['context_window_text']``.
    """
    texts: list[str] = []
    tags: list[int] = []
    for df in albums:
        cols = resolve_columns(df)
        labels = resolve_labels(df)
        member = df[labels["story_id"]] != NOISE_ID
        sub = df[member]
        ts_sub, _v = _parse_timestamps(sub[cols["timestamp"]])
        time_order = np.argsort(ts_sub, kind="stable")
        sub_sorted = sub.iloc[time_order].reset_index(drop=True)
        sub_labels = sub_sorted[cols["labels"]].tolist() if "labels" in cols else None
        sub_texts = key_photo_texts(sub_sorted[cols["caption"]].tolist(), sub_labels)
        if context:
            sub_texts = _story_context_texts(sub_sorted, cols, sub_texts)
        texts.extend(sub_texts)
        tags.extend(1 if str(v) == "Y" else 0 for v in sub_sorted[labels["key_photo"]])
    if not any(tags) or len(set(tags)) < 2:
        raise ValueError("no positive key-photo labels; cannot fit ranker")

    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=min_df)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(max_iter=2000, C=c, class_weight=class_weight, random_state=0)
    clf.fit(X, tags)
    return vec, clf


def fit_stage2_model(albums: list[pd.DataFrame], arts: dict, pipe,
                     context: bool = False) -> object:
    """Two-stage key ranker stage 2 (US-009 item 6).

    Stage-1 probabilities must be OUT-OF-FOLD for stage-2 training:
    inner GroupKFold(4) over the outer-train albums refits the stage-1
    ranker and predicts held-out s_lr.  Groupings/noise/counts come from
    the outer-fitted pipeline (segmentation is ranker-independent).
    Returns the fitted HistGradientBoostingClassifier (fixed
    hyperparameters, not tuned — per the plan).
    """
    from sklearn.model_selection import GroupKFold
    from sklearn.ensemble import HistGradientBoostingClassifier

    outer = list(range(len(albums)))
    inner_splits = list(GroupKFold(n_splits=4).split(outer, groups=outer))

    # Predicted story_ids per outer-train album from the outer-fitted pipeline.
    story_ids_by_album: list[np.ndarray] = []
    ordered_by_album: list[pd.DataFrame] = []
    order_by_album: list[np.ndarray] = []
    cols_by_album = []
    for df in albums:
        cols = resolve_columns(df)
        cols_by_album.append(cols)
        pred = pipe.process_album(df[list(cols.values())])
        story_ids_by_album.append(pred["story_id"].to_numpy(str))
        ts_ns, _valid = _parse_timestamps(df[cols["timestamp"]])
        orig = np.argsort(ts_ns, kind="stable")  # ordered row k = original row orig[k]
        order_by_album.append(orig)
        ordered_by_album.append(df.iloc[orig].reset_index(drop=True))

    # OOF stage-1 s_lr per photo (original row order).
    oof_s_lr: list[np.ndarray] = [None] * len(albums)
    for inner_train, inner_test in inner_splits:
        inner_train_albums = [albums[i] for i in inner_train]
        kvec, kclf = fit_key_ranker(inner_train_albums, context=context)
        for i in inner_test:
            cols = cols_by_album[i]
            df = albums[i]
            sub_labels = df[cols["labels"]].tolist() if "labels" in cols else None
            texts = key_photo_texts(df[cols["caption"]].tolist(), sub_labels)
            oof_s_lr[i] = kclf.predict_proba(kvec.transform(texts))[:, 1]

    X_rows, y_rows = [], []
    for i, df in enumerate(albums):
        cols = cols_by_album[i]
        labels_map = resolve_labels(df)
        ordered = ordered_by_album[i]
        orig = order_by_album[i]
        s_lr = oof_s_lr[i][orig] if oof_s_lr[i] is not None else np.zeros(len(df))
        story_ordered = story_ids_by_album[i][orig]

        feats = pipe._stage2_feature_matrix(ordered, cols, story_ordered, s_lr)
        key_truth = (ordered[labels_map["key_photo"]] == "Y").to_numpy()
        in_story = story_ordered != NOISE_ID
        for j in range(len(ordered)):
            if not in_story[j]:
                continue
            X_rows.append(feats[j])
            y_rows.append(1 if key_truth[j] else 0)

    if len(set(y_rows)) < 2:
        raise ValueError("stage-2 training has a single class")
    clf = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200,
        min_samples_leaf=50, l2_regularization=1.0, early_stopping=False,
        random_state=0,
    )
    clf.fit(np.array(X_rows, dtype=float), np.array(y_rows))
    return clf


def fit_type_photo_model(albums: list[pd.DataFrame]):
    """Per-photo type classifier for the voting arm (US-010): each photo's
    flattened caption -> its story's type.  Returns (vectorizer, model).
    Served with a soft vote across the story's photos."""
    texts: list[str] = []
    labels_y: list[str] = []
    for df in albums:
        cols = resolve_columns(df)
        labels = resolve_labels(df)
        sub_labels = df[cols["labels"]].tolist() if "labels" in cols else None
        texts.extend(key_photo_texts(df[cols["caption"]].tolist(), sub_labels))
        labels_y.extend(str(v) for v in df[labels["story_type"]])
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(max_iter=2000, C=4.0, random_state=0)
    clf.fit(X, labels_y)
    return vec, clf


def fit_burst_model(albums: list[pd.DataFrame], pipe) -> object:
    """Burst keyness model (US-011): HGB over burst features, label =
    burst contains >=1 true key.  Bursts/groupings come from the
    pipe's predicted stories (ranker-independent); fixed hyperparameters.
    Returns the fitted model (shipped as burst_model.pkl)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    X_rows, y_rows = [], []
    for df in albums:
        cols = resolve_columns(df)
        labels_map = resolve_labels(df)
        s1_scores = _burst_scores_for(df, cols, pipe)
        pred = pipe.process_album(df[list(cols.values())])
        story_ids = pred["story_id"].to_numpy(str)
        bursts, feats = pipe._burst_feature_matrix(df, cols, story_ids, s1_scores)
        true_keys = df[labels_map["key_photo"]].to_numpy(str)
        for burst, feat in zip(bursts, feats):
            X_rows.append(feat)
            y_rows.append(1 if any(true_keys[j] == "Y" for j in burst) else 0)
    if len(set(y_rows)) < 2:
        raise ValueError("burst model has a single class")
    clf = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200,
        min_samples_leaf=50, l2_regularization=1.0, early_stopping=False,
        random_state=0,
    )
    clf.fit(np.array(X_rows, dtype=float), np.array(y_rows))
    return clf


def _burst_scores_for(df: pd.DataFrame, cols: dict, pipe):
    """Stage-1 scores for a df using the pipe's ranker (helper for the
    burst trainer; the serving path computes the same via _select_key_photos)."""
    sub_labels = df[cols["labels"]].tolist() if "labels" in cols else None
    texts = key_photo_texts(df[cols["caption"]].tolist(), sub_labels)
    return pipe.key_ranker.predict_proba(pipe.key_vectorizer.transform(texts))[:, 1]


def fit_boundary_model(albums: list[pd.DataFrame], caption_vectorizer) -> object:
    """Learned boundary model (US-012 / E2): HGB over consecutive-pair
    features, label = same true story.  Trained on pairs where both photos
    are non-noise (true story_id != Noise).  Uses the SHIPPED
    caption_vectorizer (the type model's) so serving needs no new artifact.

    Features (order must match ``solution_pipeline._segment_learned``):
    [log1p gap, poi_ch, aoi_ch, poicat_ch, district_ch, city_ch, labels_ch,
     log1p haversine_km, caption_cosine].
    Returns the fitted HGB (shipped as boundary_model.pkl).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    X_rows, y_rows = [], []
    for df in albums:
        cols = resolve_columns(df)
        labels_map = resolve_labels(df)
        ts_ns, valid_ts = _parse_timestamps(df[cols["timestamp"]])
        order = np.argsort(ts_ns, kind="stable")
        true_ids = df[labels_map["story_id"]].to_numpy(str)
        raw = df[cols["caption"]].tolist()
        texts = [caption_feature_text(c) for c in raw]
        vecs = caption_vectorizer.transform(texts)  # L2-normalized rows

        city = df[cols["city"]].astype("object").to_numpy() if "city" in cols else None
        poi = df[cols["poi"]].astype("object").to_numpy() if "poi" in cols else None
        aoi = df[cols["aoi"]].astype("object").to_numpy() if "aoi" in cols else None
        poicat = df[cols["poi_cat"]].astype("object").to_numpy() if "poi_cat" in cols else None
        district = df[cols["district"]].astype("object").to_numpy() if "district" in cols else None
        labels_col = df[cols["labels"]].astype("object").to_numpy() if "labels" in cols else None
        lat = (pd.to_numeric(df[cols["lat"]], errors="coerce").to_numpy(dtype=float)
               if "lat" in cols else None)
        lon = (pd.to_numeric(df[cols["lon"]], errors="coerce").to_numpy(dtype=float)
               if "lon" in cols else None)

        from solution_pipeline import _haversine_km

        # Pairs span TRUE-noise rows: consecutive pairs of the NON-NOISE
        # subsequence (matching the serving path, where noise-first marking
        # skips rows and the chain connects across them).
        last_kept = None
        for a_idx in range(len(order)):
            i_cur = int(order[a_idx])
            if true_ids[i_cur] == NOISE_ID:
                continue
            if not valid_ts[i_cur]:
                continue
            i_prev = last_kept
            last_kept = i_cur
            if i_prev is None:
                continue
            gap = (ts_ns[i_cur] - ts_ns[i_prev]) / 1e9
            poi_ch = float(isinstance(poi[i_prev], str) and isinstance(poi[i_cur], str)
                           and poi[i_prev] != poi[i_cur]) if poi is not None else 0.0
            aoi_ch = float(isinstance(aoi[i_prev], str) and isinstance(aoi[i_cur], str)
                           and aoi[i_prev] != aoi[i_cur]) if aoi is not None else 0.0
            poicat_ch = float(isinstance(poicat[i_prev], str) and isinstance(poicat[i_cur], str)
                              and poicat[i_prev] != poicat[i_cur]) if poicat is not None else 0.0
            dist_ch = float(isinstance(district[i_prev], str) and isinstance(district[i_cur], str)
                            and district[i_prev] != district[i_cur]) if district is not None else 0.0
            city_ch = float(isinstance(city[i_prev], str) and isinstance(city[i_cur], str)
                            and city[i_prev] != city[i_cur]) if city is not None else 0.0
            lab_ch = float(isinstance(labels_col[i_prev], str) and isinstance(labels_col[i_cur], str)
                           and labels_col[i_prev] != labels_col[i_cur]) if labels_col is not None else 0.0
            d_km = 0.0
            if lat is not None:
                d_km = _haversine_km(lat[i_prev:i_prev + 1], lon[i_prev:i_prev + 1],
                                     lat[i_cur:i_cur + 1], lon[i_cur:i_cur + 1])[0]
                d_km = d_km if np.isfinite(d_km) else 0.0
            cos = float(vecs[i_prev].multiply(vecs[i_cur]).sum())
            label = 1 if true_ids[i_prev] == true_ids[i_cur] else 0
            X_rows.append([
                math.log1p(max(gap, 0.0)),
                poi_ch, aoi_ch, poicat_ch, dist_ch, city_ch, lab_ch,
                math.log1p(max(d_km, 0.0)),
                cos,
            ])
            y_rows.append(label)

    if len(set(y_rows)) < 2:
        raise ValueError("boundary model has a single class")
    clf = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200,
        min_samples_leaf=50, l2_regularization=1.0, early_stopping=False,
        random_state=0,
    )
    clf.fit(np.array(X_rows, dtype=float), np.array(y_rows))
    return clf


def fit_noise_model(albums: list[pd.DataFrame]):
    """Per-photo noise classifier (US-006): text + Labels -> P(noise).

    Returns (vectorizer, model).  Applied AFTER segmentation on the server:
    high-probability photos are re-marked Noise, which dissolves fake
    small stories and cleans true story sets.  Threshold is tuned
    end-to-end on the official score, not on classifier accuracy.
    """
    texts: list[str] = []
    tags: list[int] = []
    for df in albums:
        cols = resolve_columns(df)
        labels = resolve_labels(df)
        sub_labels = df[cols["labels"]].tolist() if "labels" in cols else None
        texts.extend(key_photo_texts(df[cols["caption"]].tolist(), sub_labels))
        tags.extend(1 if str(v) == "Noise" else 0 for v in df[labels["story_id"]])
    if len(set(tags)) < 2:
        raise ValueError("no noise labels; cannot fit noise model")

    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced", random_state=0)
    clf.fit(X, tags)
    return vec, clf


def fit_artifacts(albums: list[pd.DataFrame]) -> dict:
    """Fit everything in memory (no I/O) — also the CV fold entry point."""
    vec, clf, prior = fit_type_model(albums)
    count_reg = fit_count_model(albums)
    key_vec, key_ranker = fit_key_ranker(albums)
    noise_vec, noise_model = fit_noise_model(albums)
    return {
        "type_vectorizer": vec,
        "type_model": clf,
        "prior": prior,
        "count_model": count_reg,
        "key_vectorizer": key_vec,
        "key_ranker": key_ranker,
        "noise_vectorizer": noise_vec,
        "noise_model": noise_model,
    }


def fit_all(albums: list[pd.DataFrame], out_dir: Path = DATA_OUT) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    arts = fit_artifacts(albums)
    for name in (
        "type_vectorizer", "type_model", "count_model",
        "key_vectorizer", "key_ranker", "noise_vectorizer", "noise_model",
    ):
        with open(out_dir / f"{name}.pkl", "wb") as fh:
            pickle.dump(arts[name], fh)
    with open(out_dir / "type_prior.json", "w", encoding="utf-8") as fh:
        json.dump({"majority_type": arts["prior"]}, fh)
    return {"prior": arts["prior"]}


def main() -> int:
    train_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "train"
    if not train_dir.is_dir():
        print(f"no training data at {train_dir} — KIT: download the starter kit first")
        return 1
    albums = load_albums(train_dir)
    print(f"loaded {len(albums)} albums")
    info = fit_all(albums)
    print(f"artifacts written to {DATA_OUT}; majority type: {info['prior']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
