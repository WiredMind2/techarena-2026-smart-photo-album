# Keys-side ceiling of the artifact family: held-out within-story AUC of
# (A) 13-column-only census features vs (B) A + true-story position features.
# GroupKFold(5) by album; HGB + logistic; the question is whether ANY
# combination of non-semantic features approaches the stage-1 OOF AUC
# 0.804-0.858 (tf lane anchor) or the rank-10-implied discrimination.
# Also: cross-channel breakdown of top features by story_type (brief item 7).
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

TRUE_STORY_FEATS = {
    "row_in_story", "rel_row", "dist_story_end_rows", "story_size",
    "evt_dist_story_first", "evt_dist_story_last", "evt_story_frac",
    "is_story_first_evt", "is_story_last_evt", "is_story_first_row",
    "is_story_last_row", "burst_pos", "burst_size", "is_burst_last",
    "is_burst_first", "title_cluster_size", "is_title_last_occ",
    "title_seen_before", "is_noise_story",
}

ALBUM_FEATS = {"weekday", "day_of_month"}  # album-level confounds


def within_story_auc(y, s, stories):
    tmp = pd.DataFrame({"y": y, "s": s, "g": stories}).dropna()
    tmp["r"] = tmp.groupby("g")["s"].rank(method="average")
    g = tmp.groupby("g")["y"].agg(["sum", "count"])
    nk = g["sum"].astype(float)
    nn = g["count"].astype(float) - nk
    both = (nk > 0) & (nn > 0)
    rk = tmp[tmp.y == 1].groupby("g")["r"].sum().reindex(g.index).fillna(0.0)
    auc = ((rk - nk * (nk + 1) / 2) / (nk * nn))[both]
    w = (nk * nn)[both]
    return float((auc * w).sum() / w.sum()), float(auc.mean()), int(both.sum())


def main() -> int:
    feat = pd.read_pickle(ROOT / "eval_out" / "lane_artifact_features.pkl")
    y = feat["_key"].to_numpy(dtype=int)
    stories = feat["_story"].to_numpy()
    albums = feat["_album"].to_numpy()
    names = sorted(set(albums))
    folds = [names[i:i + 8] for i in range(0, 40, 8)]

    cols13 = [c for c in feat.columns
              if not c.startswith("_") and c not in TRUE_STORY_FEATS]
    cols_b = cols13 + sorted(TRUE_STORY_FEATS & set(feat.columns))
    # drop parse-fail sentinels (constant/degenerate)
    cols13 = [c for c in cols13 if feat[c].notna().sum() > 100 and feat[c].nunique() > 1]
    cols_b = [c for c in cols_b if feat[c].notna().sum() > 100 and feat[c].nunique() > 1]
    print(f"cols13={len(cols13)} cols_b={len(cols_b)}")

    for tag, cols in (("A: 13-col only", cols13), ("B: +true-story pos", cols_b)):
        X = feat[cols].to_numpy(dtype=float)
        oof = np.full(len(y), np.nan)
        oof_lr = np.full(len(y), np.nan)
        for f, held in enumerate(folds):
            tr = ~np.isin(albums, held)
            te = np.isin(albums, held)
            m = HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=200,
                min_samples_leaf=50, l2_regularization=1.0,
                early_stopping=False, random_state=0)
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
            lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
            lr.fit(np.nan_to_num(X[tr], nan=0.0), y[tr])
            oof_lr[te] = lr.predict_proba(np.nan_to_num(X[te], nan=0.0))[:, 1]
        mi, ma, ns = within_story_auc(y, oof, stories)
        mi2, ma2, _ = within_story_auc(y, oof_lr, stories)
        print(f"{tag}: HGB within-story AUC micro={mi:.4f} macro={ma:.4f} ({ns} stories) | "
              f"LR micro={mi2:.4f} macro={ma2:.4f}")

    # breakdown: top non-encoded features by story_type (true, census-only view)
    st = {}
    for p in sorted((ROOT / "train").glob("*.txt")):
        df = pd.read_csv(p, sep="\t", dtype=str)
        for sid, sty in zip(df["story_id"], df["story_type"]):
            st[f"{Path(p).stem}|{sid}"] = sty
    feat["_stype"] = [st.get(s, "?") for s in feat["_story"]]

    out = []
    top = ["gap_is_s", "gap_dt_diff", "has_facial_expression", "title_len",
           "labels_len", "raw_len", "gist_raw_len", "second", "n_human_tags",
           "gap_log", "is_title_last_occ", "is_burst_last"]
    lines = ["feature x story_type: P(key | feature above/below its median)"]
    for c in top:
        v = feat[c].to_numpy(dtype=float)
        med = np.nanmedian(v)
        hi = feat[(v > med)][["_stype", "_key"]].groupby("_stype")["_key"].agg(["mean", "size"])
        lo = feat[(v <= med)][["_stype", "_key"]].groupby("_stype")["_key"].agg(["mean", "size"])
        d = (hi["mean"] - lo["mean"]).sort_values(ascending=False)
        line = ", ".join(f"{k}:{d[k]:+.3f}" for k in d.index[:6])
        lines.append(f"{c:24s} n_hi={int(len(feat[v > med]))} top-diff story_types: {line}")
    print()
    print("\n".join(lines))
    (ROOT / "eval_out" / "lane_artifact_ceiling.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
