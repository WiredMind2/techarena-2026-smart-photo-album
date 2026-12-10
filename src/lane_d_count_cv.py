"""Lane D — per-story key-count model upgrade: paired GroupKFold(5) CV.

base = shipped count model: PoissonRegressor(alpha=1.0) on [log1p(size)]
       (train_models.fit_count_model; k per predicted story, clamped 1-15)
S    = upgraded count model: StandardScaler + PoissonRegressor(alpha=1.0)
       on 6 per-story features:
         [log1p(size), distinct POI count, log1p(duration s),
          story-type hashed ordinal (_stable_ordinal(type, 19)),
          mean P(noise), distinct title-cluster count]
       trained on outer-train TRUE stories, label = TRUE key count.
ORACLE = k per MATCHED predicted story set to the matched TRUE key count
       (scorer's own Hungarian-IoU matching); unmatched stories keep base k.
       This is the count-only ceiling on held-out folds.

Plumbing copied from src/stage2_cv.py / src/d1_forensic.py.  Serving path is
reconstructed once per album (two-pass): segmentation, types, stage-1 and
stage-2 scores are IDENTICAL in all three arms — the stage-2 feature columns
that carry k_pred keep the base counts in every arm, so the measured delta
isolates the selection count k (no stage-2 train/serve skew).  A full
adoption would also retrain stage-2 on the new counts (not measured here).

Adoption rule (written before measuring): adopt only if paired mean total
delta > 2 SE AND > +0.3.

Usage:  .venv/Scripts/python.exe -I src/lane_d_count_cv.py [--smoke]
        (--smoke: fold 0 only, for a fast plumbing check)
"""

from __future__ import annotations

import glob
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import score_album, INPUT_COLUMNS  # noqa: E402
from train_models import fit_artifacts, fit_stage2_model, resolve_labels  # noqa: E402

# One hash bucket per category (EXPECTED_N_CATEGORIES in train_models).
TYPE_BUCKETS = 19


# ------------------------------------------------------------- features -----


def _feature_row(size: int, poi_n: int, dur_s: float, type_ord: float,
                 noise_mean: float, title_n: int) -> list[float]:
    """One upgraded-count-model feature row.  Train and serve must match."""
    return [
        float(np.log1p(size)),
        float(poi_n),
        float(np.log1p(max(dur_s, 0.0))),
        float(type_ord),
        float(noise_mean),
        float(title_n),
    ]


def fit_upgraded_count_model(albums: list[pd.DataFrame], noise_vectorizer,
                             noise_model):
    """Poisson count model on TRUE stories of `albums`, label = TRUE key count."""
    rows, ys = [], []
    for df in albums:
        cols = sp.resolve_columns(df)
        labels = resolve_labels(df)
        tmp = df.reset_index(drop=True)
        ts_ns, valid = sp._parse_timestamps(tmp[cols["timestamp"]])
        sub_labels = ([sp._safe_str(v) for v in tmp[cols["labels"]].tolist()]
                      if "labels" in cols else None)
        try:
            noise_proba = noise_model.predict_proba(noise_vectorizer.transform(
                sp.key_photo_texts(tmp[cols["caption"]].tolist(), sub_labels)))[:, 1]
        except Exception:
            noise_proba = np.zeros(len(tmp))
        caps = [sp.parse_caption(c) if isinstance(c, str) else {}
                for c in tmp[cols["caption"]].tolist()]
        titles = [str(c.get("<TITLE>", "")) for c in caps]
        poi = tmp[cols["poi"]].tolist() if "poi" in cols else [""] * len(tmp)
        for sid, grp in tmp.groupby(labels["story_id"], sort=False):
            if sid == sp.NOISE_ID:
                continue
            idx = grp.index.to_numpy()
            size = len(idx)
            poi_n = len({sp._safe_str(poi[j]) for j in idx} - {""})
            vts = [int(ts_ns[j]) for j in idx if valid[j]]
            dur = (max(vts) - min(vts)) / 1e9 if len(vts) >= 2 else 0.0
            t_ord = sp._stable_ordinal(sp._safe_str(grp[labels["story_type"]].iloc[0]),
                                       TYPE_BUCKETS)
            n_titles = len({titles[j] for j in idx} - {""})
            rows.append(_feature_row(size, poi_n, dur, t_ord,
                                     float(np.mean(noise_proba[idx])), n_titles))
            ys.append(int((grp[labels["key_photo"]] == "Y").sum()))
    X = np.array(rows, dtype=float)
    y = np.array(ys, dtype=float)
    model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.0, max_iter=500))
    model.fit(X, y)
    return model


def fit_hgb_count_model(albums: list[pd.DataFrame], noise_vectorizer, noise_model):
    """HGB-Poisson variant of the upgraded count model (Lane D revisit probe).
    Same features, same labels; HistGradientBoostingRegressor(loss='poisson')
    with fixed hyperparameters (no tuning)."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    rows, ys = [], []
    for df in albums:
        cols = sp.resolve_columns(df)
        labels = resolve_labels(df)
        tmp = df.reset_index(drop=True)
        ts_ns, valid = sp._parse_timestamps(tmp[cols["timestamp"]])
        sub_labels = ([sp._safe_str(v) for v in tmp[cols["labels"]].tolist()]
                      if "labels" in cols else None)
        try:
            noise_proba = noise_model.predict_proba(noise_vectorizer.transform(
                sp.key_photo_texts(tmp[cols["caption"]].tolist(), sub_labels)))[:, 1]
        except Exception:
            noise_proba = np.zeros(len(tmp))
        caps = [sp.parse_caption(c) if isinstance(c, str) else {}
                for c in tmp[cols["caption"]].tolist()]
        titles = [str(c.get("<TITLE>", "")) for c in caps]
        poi = tmp[cols["poi"]].tolist() if "poi" in cols else [""] * len(tmp)
        for sid, grp in tmp.groupby(labels["story_id"], sort=False):
            if sid == sp.NOISE_ID:
                continue
            idx = grp.index.to_numpy()
            size = len(idx)
            poi_n = len({sp._safe_str(poi[j]) for j in idx} - {""})
            vts = [int(ts_ns[j]) for j in idx if valid[j]]
            dur = (max(vts) - min(vts)) / 1e9 if len(vts) >= 2 else 0.0
            t_ord = sp._stable_ordinal(sp._safe_str(grp[labels["story_type"]].iloc[0]),
                                       TYPE_BUCKETS)
            n_titles = len({titles[j] for j in idx} - {""})
            rows.append(_feature_row(size, poi_n, dur, t_ord,
                                     float(np.mean(noise_proba[idx])), n_titles))
            ys.append(int((grp[labels["key_photo"]] == "Y").sum()))
    X = np.array(rows, dtype=float)
    y = np.array(ys, dtype=float)
    model = HistGradientBoostingRegressor(
        loss="poisson", max_depth=3, learning_rate=0.05, max_iter=200,
        min_samples_leaf=50, l2_regularization=1.0, early_stopping=False,
        random_state=0)
    model.fit(X, y)
    return model


# --------------------------------------------------------- serving-side -----


def _ordered_view(album: pd.DataFrame):
    """(order, cols) — the exact sort process_album applies to the album."""
    cols = sp.resolve_columns(album)
    ts_ns, _valid = sp._parse_timestamps(album[cols["timestamp"]])
    tie_col = next(
        (c for c in album.columns if sp._normalize_column(c) == "event id"),
        cols["caption"],
    )
    tie_rank = np.argsort(
        np.array([sp._safe_str(v) for v in album[tie_col].tolist()], dtype=object),
        kind="stable",
    ).argsort()
    order = np.lexsort((tie_rank, ts_ns))
    return order, cols


def _selection_context(pipe, ordered: pd.DataFrame, cols: dict, story_ids_o: np.ndarray):
    """Stage-1 + stage-2 scores and members, exactly as _select_key_photos."""
    n = len(ordered)
    members: dict[str, list[int]] = {}
    for i, sid in enumerate(story_ids_o):
        if sid != sp.NOISE_ID:
            members.setdefault(sid, []).append(i)
    raw = ordered[cols["caption"]].tolist()
    labels = ([sp._safe_str(v) for v in ordered[cols["labels"]].tolist()]
              if "labels" in cols else None)
    texts = sp.key_photo_texts(raw, labels)
    try:
        noise_proba = pipe.noise_model.predict_proba(
            pipe.noise_vectorizer.transform(texts))[:, 1]
    except Exception:
        noise_proba = np.zeros(n)
    photo_scores: np.ndarray | None = None
    if pipe.key_vectorizer is not None and pipe.key_ranker is not None:
        try:
            photo_scores = pipe.key_ranker.predict_proba(
                pipe.key_vectorizer.transform(texts))[:, 1]
        except Exception:
            photo_scores = None
    if sp.DEFAULTS["two_stage_keys"] and photo_scores is not None:
        stage2 = pipe._stage2_scores(ordered, cols, story_ids_o, photo_scores)
        if stage2 is not None:
            photo_scores = stage2
    return {"members": members, "texts": texts, "noise_proba": noise_proba,
            "photo_scores": photo_scores}


def _select_flags(ctx: dict, counts: dict[str, int], n: int) -> np.ndarray:
    """Final per-story pick with the given k per story (else-branch of
    _select_key_photos; burst/dice/context flags are off in the shipped
    DEFAULTS)."""
    chosen: set[int] = set()
    for sid, positions in ctx["members"].items():
        k = counts.get(sid, 1)
        chosen |= sp._pick_story_keys(positions, ctx["texts"], ctx["titles"],
                                      ctx["photo_scores"], k)
    flags = np.full(n, sp.NOT_KEY, dtype=object)
    for i in chosen:
        flags[i] = sp.KEY_PHOTO
    return flags


def _upgraded_counts(pipe, ctx: dict, ordered: pd.DataFrame, cols: dict,
                     story_ids_o: np.ndarray, types_o: np.ndarray,
                     model) -> dict[str, int]:
    """k per predicted story from the upgraded 6-feature model (shipped clamps)."""
    sizes = Counter(story_ids_o.tolist())
    sizes.pop(sp.NOISE_ID, None)
    if not sizes:
        return {}
    ts_ns, valid = sp._parse_timestamps(ordered[cols["timestamp"]])
    raw = ordered[cols["caption"]].tolist()
    titles = [str(sp.parse_caption(c).get("<TITLE>", "")) if isinstance(c, str) else ""
              for c in raw]
    poi = ordered[cols["poi"]].tolist() if "poi" in cols else [""] * len(ordered)
    names = sorted(sizes)
    rows = []
    for sid in names:
        idx = [i for i, s in enumerate(story_ids_o.tolist()) if s == sid]
        size = len(idx)
        poi_n = len({sp._safe_str(poi[j]) for j in idx} - {""})
        vts = [int(ts_ns[j]) for j in idx if valid[j]]
        dur = (max(vts) - min(vts)) / 1e9 if len(vts) >= 2 else 0.0
        t_ord = sp._stable_ordinal(sp._safe_str(types_o[idx[0]]), TYPE_BUCKETS)
        n_titles = len({titles[j] for j in idx} - {""})
        rows.append(_feature_row(size, poi_n, dur, t_ord,
                                 float(np.mean(ctx["noise_proba"][idx])), n_titles))
    X = np.array(rows, dtype=float)
    preds = np.nan_to_num(np.asarray(model.predict(X), dtype=float),
                          nan=1.0, posinf=sp.DEFAULTS["key_max"])
    preds = preds * float(sp.DEFAULTS["key_count_mult"])
    ks = np.clip(np.rint(preds).astype(int), 1, sp.DEFAULTS["key_max"])
    ks = np.minimum(ks, np.array([sizes[s] for s in names]))
    return dict(zip(names, (int(k) for k in ks)))


def _match_stories(true_ids: np.ndarray, pred_ids: np.ndarray) -> dict[str, str]:
    """Scorer-identical Hungarian matching on IoU.  Returns pred_sid -> true_sid."""
    t_names = [s for s in np.unique(true_ids) if s != sp.NOISE_ID]
    p_names = [s for s in np.unique(pred_ids) if s != sp.NOISE_ID]
    match: dict[str, str] = {}
    if not t_names or not p_names:
        return match
    iou = np.zeros((len(t_names), len(p_names)))
    for a, t in enumerate(t_names):
        tset = set(np.flatnonzero(true_ids == t))
        for b, p in enumerate(p_names):
            inter = len(tset & set(np.flatnonzero(pred_ids == p)))
            if inter:
                iou[a, b] = inter / len(tset | set(np.flatnonzero(pred_ids == p)))
    rows, cols_i = linear_sum_assignment(-iou)
    for r, c in zip(rows, cols_i):
        match[str(p_names[c])] = str(t_names[r])
    return match


# ---------------------------------------------------------------- main ------


def main() -> int:
    smoke = "--smoke" in sys.argv
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)
    folds = list(np.array_split(np.arange(n), 5))
    if smoke:
        folds = folds[:1]

    arms = ("base", "up", "hgb", "oracle")
    totals = {a: {} for a in arms}
    hls = {a: {} for a in arms}
    err = {a: {"over": 0, "under": 0, "exact": 0} for a in arms}
    diffs = {a: [] for a in arms}          # k_pred - true_count per matched story
    keys_sum = {a: 0 for a in arms}        # keys picked
    keys_true_sum = 0
    replica_mismatch = 0
    n_matched = 0

    for f, test_idx in enumerate(folds):
        t0 = time.perf_counter()
        test_idx = list(int(i) for i in test_idx)
        train_albums = [albums[i][1] for i in range(n) if i not in set(test_idx)]
        arts = fit_artifacts(train_albums)
        pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        pipe.__dict__.update({
            "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
            "noise_model": arts["noise_model"], "prior_type": arts["prior"],
            "type_fallbacks_used": 0, "stage2_model": None,
        })
        pipe.stage2_model = fit_stage2_model(train_albums, arts, pipe)
        up_model = fit_upgraded_count_model(train_albums, arts["noise_vectorizer"],
                                            arts["noise_model"])
        hgb_model = fit_hgb_count_model(train_albums, arts["noise_vectorizer"],
                                        arts["noise_model"])

        for i in test_idx:
            p, album = albums[i]
            stem = Path(p).stem
            work = album[INPUT_COLUMNS].copy()  # the exact frame process_album gets
            pred = pipe.process_album(work)
            s0 = score_album(pred, album)
            totals["base"][stem] = 100 * s0["total"]
            hls["base"][stem] = 100 * s0["highlights"]

            # --- shared serving context (identical across arms) ---
            order, cols = _ordered_view(work)
            ordered = work.iloc[order].reset_index(drop=True)
            story_ids_o = pred["story_id"].to_numpy(str)[order]
            types_o = pred["story_type"].to_numpy(str)[order]
            ctx = _selection_context(pipe, ordered, cols, story_ids_o)
            ctx["titles"] = [str(sp.parse_caption(c).get("<TITLE>", ""))
                             if isinstance(c, str) else ""
                             for c in ordered[cols["caption"]].tolist()]
            counts_base = sp._story_key_counts(story_ids_o, pipe.count_model)

            # --- base replica (must equal process_album's own selection) ---
            flags_base = _select_flags(ctx, counts_base, len(ordered))
            pred_base = pred.copy()
            key_out = np.full(len(ordered), sp.NOT_KEY, dtype=object)
            key_out[order] = flags_base
            if not (pred_base["key_photo"].to_numpy(str) == key_out).all():
                replica_mismatch += 1

            # --- upgraded arm ---
            counts_up = _upgraded_counts(pipe, ctx, ordered, cols, story_ids_o,
                                         types_o, up_model)
            key_out_up = np.full(len(ordered), sp.NOT_KEY, dtype=object)
            key_out_up[order] = _select_flags(ctx, counts_up, len(ordered))
            pred_up = pred.copy()
            pred_up["key_photo"] = key_out_up
            s1 = score_album(pred_up, album)
            totals["up"][stem] = 100 * s1["total"]
            hls["up"][stem] = 100 * s1["highlights"]

            # --- HGB-Poisson count arm (Lane D revisit probe) ---
            counts_hgb = _upgraded_counts(pipe, ctx, ordered, cols, story_ids_o,
                                          types_o, hgb_model)
            key_out_hgb = np.full(len(ordered), sp.NOT_KEY, dtype=object)
            key_out_hgb[order] = _select_flags(ctx, counts_hgb, len(ordered))
            pred_hgb = pred.copy()
            pred_hgb["key_photo"] = key_out_hgb
            s_hgb = score_album(pred_hgb, album)
            totals["hgb"][stem] = 100 * s_hgb["total"]
            hls["hgb"][stem] = 100 * s_hgb["highlights"]

            # --- oracle arm ---
            true_ids = album["story_id"].to_numpy(str)
            true_keys = album["key_photo"].to_numpy(str)
            match = _match_stories(true_ids, pred["story_id"].to_numpy(str))
            counts_or = dict(counts_base)
            for p_sid, t_sid in match.items():
                t_rows = np.flatnonzero(true_ids == t_sid)
                counts_or[p_sid] = int((true_keys[t_rows] == "Y").sum())
                n_matched += 1
                keys_true_sum += counts_or[p_sid]
            key_out_or = np.full(len(ordered), sp.NOT_KEY, dtype=object)
            key_out_or[order] = _select_flags(ctx, counts_or, len(ordered))
            pred_or = pred.copy()
            pred_or["key_photo"] = key_out_or
            s2 = score_album(pred_or, album)
            totals["oracle"][stem] = 100 * s2["total"]
            hls["oracle"][stem] = 100 * s2["highlights"]

            # --- per-story count errors vs the matched TRUE count ---
            for arm, counts in (("base", counts_base), ("up", counts_up),
                                ("oracle", counts_or)):
                for p_sid, t_sid in match.items():
                    if p_sid not in counts:
                        continue
                    tc = int((true_keys[np.flatnonzero(true_ids == t_sid)] == "Y").sum())
                    kk = counts[p_sid]
                    if kk > tc:
                        err[arm]["over"] += 1
                    elif kk < tc:
                        err[arm]["under"] += 1
                    else:
                        err[arm]["exact"] += 1
                    diffs[arm].append(kk - tc)
            keys_sum["base"] += int((key_out == sp.KEY_PHOTO).sum())
            keys_sum["up"] += int((key_out_up == sp.KEY_PHOTO).sum())
            keys_sum["oracle"] += int((key_out_or == sp.KEY_PHOTO).sum())
        print(f"fold {f}: done in {time.perf_counter() - t0:.0f}s", flush=True)

    # ---------------- aggregation ----------------
    stems = sorted(totals["base"])
    print(f"\nalbums scored: {len(stems)}  (replica mismatches: {replica_mismatch})")
    for a in arms:
        print(f"{a:>6}: mean_total={np.mean([totals[a][s] for s in stems]):.2f}  "
              f"mean_hl={np.mean([hls[a][s] for s in stems]):.2f}  "
              f"keys_picked={keys_sum[a]}")
    print(f"true keys in matched stories: {keys_true_sum}")

    for cand in ("up", "hgb", "oracle"):
        deltas = np.array([totals[cand][s] - totals["base"][s] for s in stems])
        mean = float(deltas.mean())
        se = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
        hl_mean = float(np.mean([hls[cand][s] - hls["base"][s] for s in stems]))
        print(f"\npaired delta {cand}-base: total {mean:+.3f}  SE {se:.3f}  "
              f">2SE={mean > 2 * se}  hl {hl_mean:+.3f}")
        for ff, test_idx in enumerate(folds):
            d = [totals[cand][Path(albums[i][0]).stem] - totals["base"][Path(albums[i][0]).stem]
                 for i in test_idx]
            print(f"  fold {ff}: mean delta {np.mean(d):+.3f}")

    print("\nper-story count error vs matched true count (all folds):")
    for a in arms:
        t = sum(err[a].values())
        d = np.array(diffs[a], dtype=float) if diffs[a] else np.array([0.0])
        print(f"  {a:>6}: over={err[a]['over']}  under={err[a]['under']}  "
              f"exact={err[a]['exact']}  (n={t})  mean diff={d.mean():+.3f}  "
              f"|diff| p50={np.median(np.abs(d)):.1f}")

    up_mean = float(np.mean([totals["up"][s] - totals["base"][s] for s in stems]))
    up_se = float(np.std([totals["up"][s] - totals["base"][s] for s in stems],
                         ddof=1) / np.sqrt(len(stems)))
    adopt = up_mean > 2 * up_se and up_mean > 0.3
    print(f"\nADOPT upgraded count model" if adopt else
          "\nREJECT - keep the single-feature count model")
    print(f"(rule: paired mean delta > 2 SE and > +0.3; got {up_mean:+.3f} "
          f"vs 2*SE={2 * up_se:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
