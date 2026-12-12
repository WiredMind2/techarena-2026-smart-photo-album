# Cheap kill test for the Gap_from_prev boundary signal: pair-level
# link/no-link AUC, GroupKFold(5) by album, base 9-feature boundary model
# (fit_boundary_model layout) vs the same + gap-string features.
# Base features (train_models.fit_boundary_model order):
#   [log1p dt_pub, poi_ch, aoi_ch, poicat_ch, district_ch, city_ch,
#    labels_ch, log1p d_km, caption_cosine]
# Gap features added: [log1p gap_str_sec, gap_is_s, gap_is_m, gap_is_h]
from __future__ import annotations

import glob
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import solution_pipeline as sp
from solution_pipeline import _haversine_km, caption_feature_text, resolve_columns
from train_models import _parse_timestamps, resolve_labels

GAP_RE = re.compile(r"^(\d+)([smhd])$")
MULT = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def gap_features(df: pd.DataFrame, cols) -> np.ndarray:
    gap_col = next(c for c in df.columns if sp._normalize_column(c) == "gap from prev")
    raw = df[gap_col]
    vals = np.zeros((len(df), 4), dtype=float)
    for i, s in enumerate(raw.tolist()):
        m = GAP_RE.match(str(s).strip()) if isinstance(s, str) else None
        if m:
            v = float(m.group(1)) * MULT[m.group(2)]
            vals[i, 0] = math.log1p(v)
            if m.group(2) == "s":
                vals[i, 1] = 1.0
            elif m.group(2) == "m":
                vals[i, 2] = 1.0
            elif m.group(2) == "h":
                vals[i, 3] = 1.0
    return vals


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(Path(p).stem, pd.read_csv(p, sep="\t")) for p in paths]
    names = [s for s, _ in albums]
    folds = [names[i:i + 8] for i in range(0, 40, 8)]

    # build pair tables per album once
    pair_tables = {}
    for stem, df in albums:
        cols = resolve_columns(df)
        labels_map = resolve_labels(df)
        ts_ns, valid_ts = _parse_timestamps(df[cols["timestamp"]])
        order = np.argsort(ts_ns, kind="stable")
        true_ids = df[labels_map["story_id"]].to_numpy(str)
        raw = df[cols["caption"]].tolist()

        # use the SHIPPED caption vectorizer? For a pair test we need a
        # vectorizer; fit a per-run global one on ALL albums would leak text
        # stats across folds. The shipped boundary model shares the type
        # model's vectorizer (fit per fold in serving). Here: fit on the
        # 32 training albums of each fold (same as the gate would).
        pair_tables[stem] = (df, cols, labels_map, ts_ns, valid_ts, order,
                             true_ids, raw, gap_features(df, cols))

    from sklearn.feature_extraction.text import TfidfVectorizer

    rows_out = []
    for f, held in enumerate(folds):
        train_stems = [s for s in names if s not in held]
        texts = []
        for s in train_stems:
            df, cols, lm, *_ = pair_tables[s]
            texts.extend(caption_feature_text(c) for c in df[cols["caption"]].tolist())
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        vec.fit(texts)

        Xb, Xg, yv, is_held = [], [], [], []
        for stem in names:
            df, cols, lm, ts_ns, valid_ts, order, true_ids, raw, gf = pair_tables[stem]
            held_flag = stem in held
            city = df[cols["city"]].astype("object").to_numpy() if "city" in cols else None
            poi = df[cols["poi"]].astype("object").to_numpy() if "poi" in cols else None
            aoi = df[cols["aoi"]].astype("object").to_numpy() if "aoi" in cols else None
            poicat = df[cols["poi_cat"]].astype("object").to_numpy() if "poi_cat" in cols else None
            district = df[cols["district"]].astype("object").to_numpy() if "district" in cols else None
            labels_col = df[cols["labels"]].astype("object").to_numpy() if "labels" in cols else None
            lat = pd.to_numeric(df[cols["lat"]], errors="coerce").to_numpy(dtype=float) if "lat" in cols else None
            lon = pd.to_numeric(df[cols["lon"]], errors="coerce").to_numpy(dtype=float) if "lon" in cols else None
            vecs = vec.transform([caption_feature_text(c) for c in raw])

            last_kept = None
            for a_idx in range(len(order)):
                i_cur = int(order[a_idx])
                if true_ids[i_cur] == sp.NOISE_ID or not valid_ts[i_cur]:
                    continue
                i_prev = last_kept
                last_kept = i_cur
                if i_prev is None:
                    continue
                gap = (ts_ns[i_cur] - ts_ns[i_prev]) / 1e9

                def ch(arr):
                    if arr is None:
                        return 0.0
                    x, y = arr[i_prev], arr[i_cur]
                    return float(isinstance(x, str) and isinstance(y, str) and x != y)

                d_km = 0.0
                if lat is not None:
                    d_km = _haversine_km(lat[i_prev:i_prev + 1], lon[i_prev:i_prev + 1],
                                         lat[i_cur:i_cur + 1], lon[i_cur:i_cur + 1])[0]
                    d_km = d_km if np.isfinite(d_km) else 0.0
                cos = float(vecs[i_prev].multiply(vecs[i_cur]).sum())
                base = [math.log1p(max(gap, 0.0)), ch(poi), ch(aoi), ch(poicat),
                        ch(district), ch(city), ch(labels_col),
                        math.log1p(max(d_km, 0.0)), cos]
                Xb.append(base)
                Xg.append(base + list(gf[i_cur]))
                yv.append(1 if true_ids[i_prev] == true_ids[i_cur] else 0)
                is_held.append(held_flag)

        Xb = np.array(Xb, dtype=float)
        Xg = np.array(Xg, dtype=float)
        yv = np.array(yv)
        tr = ~np.array(is_held)

        def hyper():
            return HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=200,
                min_samples_leaf=50, l2_regularization=1.0,
                early_stopping=False, random_state=0)

        if tr.sum() == 0 or yv[tr].sum() in (0, tr.sum()) or (~tr).sum() == 0:
            continue
        m_b = hyper().fit(Xb[tr], yv[tr])
        m_g = hyper().fit(Xg[tr], yv[tr])
        pb = m_b.predict_proba(Xb[~tr])[:, 1]
        pg = m_g.predict_proba(Xg[~tr])[:, 1]
        yh = yv[~tr]
        auc_b = roc_auc_score(yh, pb)
        auc_g = roc_auc_score(yh, pg)
        # gap-only model
        m_only = hyper().fit(Xg[tr][:, 9:], yv[tr])
        p_only = m_only.predict_proba(Xg[~tr][:, 9:])[:, 1]
        auc_only = roc_auc_score(yh, p_only)
        # decisions at the shipped threshold 0.5: link if p >= 0.5
        cut_b = pb < 0.5
        cut_g = pg < 0.5
        true_cut = yh == 0
        rows_out.append(dict(
            fold=f, n_held=int(len(yh)),
            auc_base=auc_b, auc_gap=auc_g, auc_gap_only=auc_only,
            agree=float((cut_b == cut_g).mean()),
            flips=int((cut_b != cut_g).sum()),
            prec_base=float(((~cut_b) == (yh == 1)).mean()),
            rec_cut_base=float((cut_b == true_cut).mean()),
            err_base=int((cut_b != true_cut).sum()),
            err_gap=int((cut_g != true_cut).sum()),
        ))
        print(rows_out[-1])

    res = pd.DataFrame(rows_out)
    print()
    print(res.mean(numeric_only=True).round(4).to_string())
    (ROOT / "eval_out" / "lane_artifact_boundary_pairtest.txt").write_text(
        res.to_string(index=False) + "\n\n" + res.mean(numeric_only=True).round(4).to_string(),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
