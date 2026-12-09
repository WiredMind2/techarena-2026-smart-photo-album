"""Lane B - stage-2 feature wave 2 (experiment lane; nothing here is shipped).

Extends the shipped stage-2 key-ranker matrix (``pipe._stage2_feature_matrix``,
28 columns in the current tree) with 9 appended columns:

  L0 rest_n_entries          len(<REST_ENTITY>)  -- NOTE: duplicates shipped
                             base col 20 (kept per the brief, so the wave is
                             reproducible against its spec)
  L1 rest_first_type_ord     stable md5 ordinal (64 buckets) of the first
                             <REST_ENTITY> entry's type value (JSON insertion
                             order); empty/missing -> md5("")%64
  L2 scene_weather_ord       stable md5 ordinal (4 buckets, per brief) of
                             <SCENE>.weather
  L3 cat_key_prior_oof       P(key | Labels category), OUT-OF-FOLD, smoothed
  L4 expr_key_prior_oof      P(key | facial_expression bucket, md5%8), OOF
  L5 story_type_ord          predicted story type -> index in the fold type
                             model's sorted ``classes_`` (collision-free
                             stable ordinal; unseen type -> len(classes)).
                             The brief said "hashed ordinal": md5%N would
                             collide ~5 pairs of the 19 real categories, so
                             the deterministic classes_ index is used instead
                             (same stability, no collisions).
  L6 type_cohort_score_rank  rank of this photo by stage-1 score among all
                             NON-NOISE album photos whose story has the same
                             predicted type, normalized to [0,1].  The brief's
                             "rank-in-story within same-type photos": a story
                             has ONE type, so within-story same-type rank
                             would duplicate shipped cols 2/8 exactly -- the
                             album-wide same-type cohort is the non-trivial
                             reading and is what is implemented.
  L7 burst_rel_pos           position within the title-BURST (maximal run of
                             consecutive same-title photos inside the story's
                             time order), normalized to [0,1]; not the
                             shipped title-cluster (which spans the story)
  L8 burst_size              title-burst length (1 = singleton shot)

Leakage rules (per brief; enforced by ``build_rate_tables`` + the fold map):
  - Priors are computed from GROUND-TRUTH labels of the outer-train albums
    ONLY, over ground-truth in-story rows (true story_id != Noise).
  - Stage-2 TRAINING rows of outer-train album i use rates from albums
    OUTSIDE album i's inner GroupKFold(4) fold -- the same fold structure
    ``train_models.fit_stage2_model`` uses for its OOF stage-1 scores.
  - Serve rows (album fingerprint absent from the fold map) use the full
    outer-train rates.  Held-out albums contribute to no table.
  - Never full-data rates for training rows, never held-out data at all.

Train/serve parity: ``lane_b_cv`` monkey-patches ``pipe._stage2_feature_matrix``
with the same wrapper for BOTH the extended stage-2 fit and the scoring path,
so the extended matrix is byte-identical on both sides.

Usage (driver side): see ``src/lane_b_cv.py``.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from solution_pipeline import (  # noqa: E402
    NOISE_ID,
    NOISE_TYPE,
    _parse_timestamps,
    _predict_story_types,
    _safe_str,
    _stable_ordinal,
    parse_caption,
    resolve_columns,
)

N_LANE_FEATURES = 9
LANE_NAMES = [
    "rest_n_entries",
    "rest_first_type_ord",
    "scene_weather_ord",
    "cat_key_prior_oof",
    "expr_key_prior_oof",
    "story_type_ord",
    "type_cohort_score_rank",
    "burst_rel_pos",
    "burst_size",
]

EXPR_BUCKETS = 8       # brief: facial_expression hashed bucket
WEATHER_BUCKETS = 4    # brief: stable md5 % 4
REST_TYPE_BUCKETS = 64  # 15 observed type tags; 64 keeps md5 collisions rare
PRIOR_SHRINK = 20.0    # pseudo-photo count toward the global rate


# ------------------------------------------------------------------ buckets --

def album_fingerprint(df: pd.DataFrame, cols: dict[str, str]) -> str:
    """Order-invariant album identity: md5 over the SORTED caption strings.

    The stage-2 matrix builder receives ``ordered`` (a time-permuted copy of
    the album), so the fingerprint must not depend on row order.
    """
    caps = sorted(_safe_str(v) for v in df[cols["caption"]].tolist())
    return hashlib.md5("\x1e".join(caps).encode("utf-8")).hexdigest()


def _photo_buckets(ordered_df: pd.DataFrame, cols: dict[str, str]):
    """Per-photo caption-derived buckets + normalized Labels string."""
    n = len(ordered_df)
    rest_n = np.zeros(n)
    rest_ord = np.zeros(n)
    weather = np.zeros(n)
    expr = np.zeros(n)
    labels_norm = [""] * n

    raw = ordered_df[cols["caption"]].tolist()
    labels_raw = ordered_df[cols["labels"]].tolist() if "labels" in cols else [""] * n
    for j in range(n):
        c = raw[j]
        cap = parse_caption(c) if isinstance(c, str) else {}

        rest = cap.get("<REST_ENTITY>")
        if isinstance(rest, dict) and rest:
            rest_n[j] = float(len(rest))
            first_val = next(iter(rest.values()), "")
            rest_ord[j] = _stable_ordinal(_safe_str(first_val), REST_TYPE_BUCKETS)
        else:
            rest_ord[j] = _stable_ordinal("", REST_TYPE_BUCKETS)

        scene = cap.get("<SCENE>")
        w = _safe_str(scene.get("weather", "")) if isinstance(scene, dict) else ""
        weather[j] = _stable_ordinal(w, WEATHER_BUCKETS)

        expr_s = ""
        main = cap.get("<MAIN_ENTITY>")
        if isinstance(main, dict):
            for _k, v in main.items():
                if isinstance(v, dict) and "facial_expression" in v:
                    expr_s = _safe_str(v.get("facial_expression"))
                    break
        expr[j] = _stable_ordinal(expr_s, EXPR_BUCKETS)

        labels_norm[j] = _safe_str(labels_raw[j]).strip().lower()
    return rest_n, rest_ord, weather, expr, labels_norm


# ------------------------------------------------------------- OOF priors ----

def _merge_counts(dst: dict, src: dict) -> None:
    for kind in ("cat", "expr"):
        d = dst[kind]
        for b, (nb, yb) in src[kind].items():
            cur = d.get(b)
            d[b] = (cur[0] + nb, cur[1] + yb) if cur else (nb, yb)
    dst["tot"][0] += src["tot"][0]
    dst["tot"][1] += src["tot"][1]


def _album_counts(df: pd.DataFrame) -> dict:
    """Ground-truth bucket counts for one album: n and #key over rows whose
    TRUE story_id != Noise, keyed by Labels category and expression bucket."""
    from train_models import resolve_labels  # local import: fitting-side only

    cols = resolve_columns(df)
    lab = resolve_labels(df)
    true_ids = df[lab["story_id"]].tolist()
    keys = df[lab["key_photo"]].tolist()
    out = {"cat": {}, "expr": {}, "tot": [0, 0]}

    rest_n, _ro, _w, expr_b, labels_norm = _photo_buckets(df, cols)
    del rest_n  # only buckets needed here
    for j in range(len(df)):
        if _safe_str(true_ids[j]) == NOISE_ID:
            continue
        y = 1 if _safe_str(keys[j]) == "Y" else 0
        cat = labels_norm[j]
        eb = int(expr_b[j])
        c = out["cat"].get(cat)
        out["cat"][cat] = (c[0] + 1, c[1] + y) if c else (1, y)
        e = out["expr"].get(eb)
        out["expr"][eb] = (e[0] + 1, e[1] + y) if e else (1, y)
        out["tot"][0] += 1
        out["tot"][1] += y
    return out


def build_rate_tables(albums: list[pd.DataFrame], fold_of_fp: dict[str, int]) -> dict:
    """OOF P(key|.) rate tables from the outer-train ground-truth labels.

    ``fold_of_fp`` maps album fingerprint -> inner GroupKFold(4) fold (the
    same folds ``fit_stage2_model`` uses).  The table for fold f is built
    from every album whose fold != f, so a training row never sees a rate
    that includes its own album.  ``all`` is the full outer-train table
    (used only for serve rows / outer-test albums).

    Returns {"by_fold": [table_f], "all": table, "global": float}.
    table = {"cat": {bucket: (n, keys)}, "expr": {...}, "tot": [n, keys]}
    """
    n_inner = (max(fold_of_fp.values()) + 1) if fold_of_fp else 1
    by_fold = [{"cat": {}, "expr": {}, "tot": [0, 0]} for _ in range(n_inner)]
    all_t = {"cat": {}, "expr": {}, "tot": [0, 0]}
    for df in albums:
        cols = resolve_columns(df)
        fp = album_fingerprint(df, cols)
        counts = _album_counts(df)
        fold = fold_of_fp.get(fp)
        for f, table in enumerate(by_fold):
            if f != fold:  # leave-own-fold-out; serve-only albums fold=None
                _merge_counts(table, counts)
        _merge_counts(all_t, counts)
    tot_n, tot_y = all_t["tot"]
    global_rate = (tot_y / tot_n) if tot_n else 0.0
    return {"by_fold": by_fold, "all": all_t, "global": float(global_rate)}


def _rate(table: dict, kind: str, bucket, global_rate: float) -> float:
    """Smoothed key rate: (keys + S*global) / (n + S); unseen bucket -> ~global."""
    n, y = table[kind].get(bucket, (0, 0))
    return (y + PRIOR_SHRINK * global_rate) / (n + PRIOR_SHRINK)


# ------------------------------------------------- types / cohort / bursts ---

def _predicted_types(pipe, ordered_df: pd.DataFrame, cols: dict[str, str],
                     story_ids: np.ndarray):
    """One predicted type per photo via the pipeline's OWN
    ``_predict_story_types`` (identical flags -> identical predictions as
    the serving path).  Also returns the fold type model's sorted classes."""
    try:
        # Module-level function (solution_pipeline.py:557) -- the exact code
        # path process_album uses, so flags/behavior match serving.
        types = _predict_story_types(
            ordered_df, None, story_ids, cols,
            pipe.type_vectorizer, pipe.type_model,
            getattr(pipe, "prior_type", None),
            getattr(pipe, "type_photo_vectorizer", None),
            getattr(pipe, "type_photo_model", None),
        )
    except Exception:
        fallback = getattr(pipe, "prior_type", None) or "unknown"
        types = np.array(
            [NOISE_TYPE if s == NOISE_ID else fallback for s in story_ids],
            dtype=object,
        )
    try:
        classes = [str(c) for c in np.asarray(pipe.type_model.classes_)]
    except Exception:
        classes = []
    return types, classes


def _type_ordinal(t: str, classes: list[str], cache: dict) -> float:
    v = cache.get(t)
    if v is None:
        v = float(classes.index(t)) if t in classes else float(len(classes))
        cache[t] = v
    return v


def _cohort_score_ranks(story_ids: np.ndarray, types_arr: np.ndarray,
                        photo_scores: np.ndarray) -> np.ndarray:
    """Rank by stage-1 score within the album-wide same-type cohort
    (non-noise photos only; ordered is time-sorted so ascending index is
    ascending time and Python's stable sort keeps ties in time order)."""
    n = len(story_ids)
    out = np.zeros(n)
    cohorts: dict[str, list[int]] = {}
    for j in range(n):
        if story_ids[j] != NOISE_ID:
            cohorts.setdefault(str(types_arr[j]), []).append(j)
    for idxs in cohorts.values():
        if len(idxs) == 1:
            continue  # stays 0.0
        order = sorted(idxs, key=lambda j: -float(photo_scores[j]))
        m = len(order)
        for rank, j in enumerate(order):
            out[j] = rank / (m - 1)
    return out


def _burst_features(t_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Position within + size of each maximal consecutive same-title run."""
    m = len(t_ids)
    rel = np.zeros(m)
    size = np.zeros(m)
    r = 0
    while r < m:
        e = r + 1
        while e < m and t_ids[e] == t_ids[r]:
            e += 1
        b = e - r
        for rr in range(r, e):
            size[rr] = float(b)
            rel[rr] = (rr - r) / (b - 1) if b > 1 else 0.0
        r = e
    return rel, size


# ---------------------------------------------------------------- assembly ---

def _lane_columns(ordered_df: pd.DataFrame, cols: dict[str, str],
                  story_ids: np.ndarray, info: dict) -> np.ndarray:
    """(n, N_LANE_FEATURES) block; order matches LANE_NAMES."""
    n = len(ordered_df)
    rest_n, rest_ord, weather, expr_b, labels_norm = _photo_buckets(ordered_df, cols)

    tables = info["tables"]
    fp = album_fingerprint(ordered_df, cols)
    fold_of_fp = info.get("fold_of_fp", {})
    table = tables["by_fold"][fold_of_fp[fp]] if fp in fold_of_fp else tables["all"]
    g = float(tables["global"])
    cat_prior = np.array([_rate(table, "cat", c, g) for c in labels_norm])
    expr_prior = np.array([_rate(table, "expr", int(b), g) for b in expr_b])

    pipe = info["pipe"]
    photo_scores = np.asarray(info["photo_scores"], dtype=float)
    types_arr, classes = _predicted_types(pipe, ordered_df, cols, story_ids)
    cache: dict[str, float] = {}
    type_ord = np.array(
        [_type_ordinal(str(types_arr[j]), classes, cache) for j in range(n)]
    )
    cohort = _cohort_score_ranks(story_ids, types_arr, photo_scores)

    ts_ns, _valid = _parse_timestamps(ordered_df[cols["timestamp"]])
    raw = ordered_df[cols["caption"]].tolist()
    burst_rel = np.zeros(n)
    burst_size = np.zeros(n)
    members: dict[str, list[int]] = {}
    for i, sid in enumerate(story_ids):
        if sid != NOISE_ID:
            members.setdefault(sid, []).append(i)
    for positions in members.values():
        pos = sorted(positions, key=lambda j: int(ts_ns[j]))
        t_ids = [
            str(parse_caption(raw[j]).get("<TITLE>", ""))
            if isinstance(raw[j], str) else ""
            for j in pos
        ]
        rel, size = _burst_features(t_ids)
        for k, j in enumerate(pos):
            burst_rel[j] = rel[k]
            burst_size[j] = size[k]

    return np.column_stack([
        rest_n, rest_ord, weather,
        cat_prior, expr_prior,
        type_ord, cohort,
        burst_rel, burst_size,
    ])


def append_lane_features(base_matrix, ordered_df: pd.DataFrame,
                         cols: dict[str, str], story_ids: np.ndarray,
                         oof_split_info: dict) -> np.ndarray:
    """Append the 9 lane columns to the shipped stage-2 base matrix.

    ``oof_split_info`` keys:
      tables      -- from ``build_rate_tables`` (required)
      fold_of_fp  -- {album fingerprint -> inner fold} for outer-train
                     albums; absent fingerprint => serve mode (full rates)
      pipe        -- the extended pipe (for predicted types)
      photo_scores-- stage-1 scores for THIS call (set by the wrapper)

    NEVER raises and always returns base width + N_LANE_FEATURES: on any
    failure the lane block falls back to safe constants (global key rate in
    the two prior columns, 0 elsewhere) with a loud stderr line, so train
    and serve dimensions can never drift apart silently.
    """
    base = np.asarray(base_matrix, dtype=float)
    n = len(ordered_df)
    base_w = base.shape[1]
    out = np.zeros((n, base_w + N_LANE_FEATURES), dtype=float)
    out[:, :base_w] = base
    try:
        lane = _lane_columns(ordered_df, cols, story_ids, oof_split_info)
        if lane.shape != (n, N_LANE_FEATURES):
            raise ValueError(f"lane block shape {lane.shape} != {(n, N_LANE_FEATURES)}")
    except Exception as exc:  # defensive: a raise here would silently drop
        # the whole stage-2 (train_models.fit_stage2_model has no try, but
        # solution_pipeline._stage2_scores swallows everything -> stage-1).
        print(f"[lane_b] lane features failed ({exc!r}); safe defaults",
              file=sys.stderr, flush=True)
        lane = np.zeros((n, N_LANE_FEATURES))
        g = float(oof_split_info.get("tables", {}).get("global", 0.0))
        lane[:, 3] = g
        lane[:, 4] = g
    out[:, base_w:] = np.nan_to_num(lane, nan=0.0, posinf=0.0, neginf=0.0)
    return out
