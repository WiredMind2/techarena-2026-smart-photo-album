"""Local scorer implementing the three metrics from the competition brief.

PLACEHOLDER — KIT: the starter kit ships the official scoring script with
identical code to the evaluation server.  This module approximates it from
the brief text so development can proceed before the kit lands; swap it
for the official one in ``US-004`` and keep this file only as reference.

Brief metrics (per album, averaged, scale 0-100):
1. Categorization accuracy (30%): share of photos with correct story_type.
2. Division quality (30%): true/predicted stories matched one-to-one by
   IoU of their photo sets; sum of matched IoUs / max(N_true, N_pred).
3. Key-photo F1 (40%).

Assumptions marked ASSUMPTION: are inferred from the brief, not verified
against the official scorer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NOISE_ID = "Noise"
WEIGHTS = (0.3, 0.3, 0.4)


def _align(true_df: pd.DataFrame, pred_df: pd.DataFrame, id_col: str):
    """Row-align truth and prediction on id_col (order does not matter)."""
    if id_col in true_df.columns and id_col in pred_df.columns:
        t = true_df.sort_values(id_col).reset_index(drop=True)
        p = pred_df.sort_values(id_col).reset_index(drop=True)
        if not (t[id_col].to_numpy() == p[id_col].to_numpy()).all():
            raise ValueError("event_id sets differ between truth and prediction")
        return t, p
    if len(true_df) != len(pred_df):
        raise ValueError("no id column and row counts differ; cannot align")
    # ASSUMPTION: positional fallback only when no id column exists.
    return true_df.reset_index(drop=True), pred_df.reset_index(drop=True)


def _iou_sets(a: set, b: set) -> float:
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def division_score(true_ids: pd.Series, pred_ids: pd.Series) -> float:
    """One-to-one greedy IoU matching (PLACEHOLDER for the official matcher)."""
    true_sets: dict[object, set] = {}
    for sid, group in true_ids.groupby(true_ids):
        if sid == NOISE_ID:
            continue
        true_sets[sid] = set(group.index)
    pred_sets: dict[object, set] = {}
    for sid, group in pred_ids.groupby(pred_ids):
        if sid == NOISE_ID:
            continue
        pred_sets[sid] = set(group.index)

    n_true, n_pred = len(true_sets), len(pred_sets)
    if n_true == 0 and n_pred == 0:
        return 1.0
    if n_true == 0 or n_pred == 0:
        return 0.0

    # All pair IoUs, matched greedily best-first (one-to-one).
    pairs = []
    for ti, tset in true_sets.items():
        for pi, pset in pred_sets.items():
            iou = _iou_sets(tset, pset)
            if iou > 0.0:
                pairs.append((iou, ti, pi))
    pairs.sort(reverse=True)
    used_t: set = set()
    used_p: set = set()
    matched_sum = 0.0
    for iou, ti, pi in pairs:
        if ti in used_t or pi in used_p:
            continue
        used_t.add(ti)
        used_p.add(pi)
        matched_sum += iou
    return matched_sum / max(n_true, n_pred)


def key_photo_f1(true_keys: pd.Series, pred_keys: pd.Series) -> float:
    """Micro F1 over photos (ASSUMPTION: granularity; official scorer may
    compute per-story macro F1)."""
    t = (true_keys == "Y").to_numpy()
    p = (pred_keys == "Y").to_numpy()
    tp = int((t & p).sum())
    fp = int((~t & p).sum())
    fn = int((t & ~p).sum())
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return 2 * prec * rec / (prec + rec)


def categorization_accuracy(true_types: pd.Series, pred_types: pd.Series) -> float:
    return float((true_types.to_numpy() == pred_types.to_numpy()).mean())


def score_album(true_df: pd.DataFrame, pred_df: pd.DataFrame, id_col: str = "event_id") -> dict:
    t, p = _align(true_df, pred_df, id_col)
    cat = categorization_accuracy(t["story_type"], p["story_type"])
    div = division_score(t["story_id"], p["story_id"])
    f1 = key_photo_f1(t["key_photo"], p["key_photo"])
    total = (WEIGHTS[0] * cat + WEIGHTS[1] * div + WEIGHTS[2] * f1) * 100.0
    return {
        "categorization": cat,
        "division": div,
        "key_f1": f1,
        "total": total,
    }


def score_album_set(albums: list[tuple[pd.DataFrame, pd.DataFrame]], id_col: str = "event_id") -> dict:
    """Mean of per-album scores (the brief's protocol) + spread."""
    rows = [score_album(t, p, id_col) for t, p in albums]
    agg = {}
    for metric in ("categorization", "division", "key_f1", "total"):
        vals = np.array([r[metric] for r in rows], dtype=float)
        agg[metric] = {"mean": float(vals.mean()), "std": float(vals.std()), "per_album": vals.tolist()}
    return agg
