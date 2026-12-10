"""Definitive 8-arm grid: learned boundaries x two-stage x lexicons, all on
identical folds with identical non-grid artifacts (ctx/delta/union type as
shipped).  Every arm shares the SAME fold-fitted base models; the grid arms
differ only in the three decision flags.

Arms:
  base_rule_2s26   rule segmentation + two-stage (26-dim)  == P5 shipped server 75.9
  learned_2s31     learned boundaries + two-stage (31-dim lexicon)
  learned_2s28     learned boundaries + two-stage (28-dim, no lexicons)
  learned_stage1   learned boundaries + stage-1 selection only
  rule_stage1      rule segmentation + stage-1 only
  rule_2s31        rule segmentation + two-stage (31-dim lexicon)
  learned_nolex_2s31 == learned_2s28 (same arm, kept for naming clarity)
  base_rule_2s28   rule segmentation + two-stage (28-dim delta, no lexicons)

All arms: noise-first ON (adopted), ctx/delta/union-type ON (adopted).
Adoption: paired delta vs base_rule_2s26 > 2 SE and > +0.3.

Usage:  .venv/Scripts/python.exe -I src/grid_cv.py
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import score_album, INPUT_COLUMNS  # noqa: E402
from train_models import (  # noqa: E402
    fit_artifacts, fit_stage2_model, fit_boundary_model,
)

GRID = {
    "base_rule_2s26": {"learned_boundaries": False, "two_stage_keys": True,
                       "delta_text_features": False},
    "learned_2s31": {"learned_boundaries": True, "two_stage_keys": True,
                     "delta_text_features": True},
    "learned_2s28": {"learned_boundaries": True, "two_stage_keys": True,
                     "delta_text_features": False},
    "learned_stage1": {"learned_boundaries": True, "two_stage_keys": False},
    "rule_stage1": {"learned_boundaries": False, "two_stage_keys": False},
    "rule_2s31": {"learned_boundaries": False, "two_stage_keys": True,
                  "delta_text_features": True},
}


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    per_arm: dict[str, dict[str, float]] = {a: {} for a in GRID}
    seg_rows: dict[str, list[float]] = {a: [] for a in GRID}
    hl_rows: dict[str, list[float]] = {a: [] for a in GRID}
    for f, test_idx in enumerate(np.array_split(np.arange(n), 5)):
        test_idx = list(test_idx)
        train_albums = [albums[i][1] for i in range(n) if i not in set(test_idx)]
        arts = fit_artifacts(train_albums)
        # per-fold union type model (word+char) — shipped artifacts were fit
        # the same way on all 40; the boundary model keeps word-only cosines
        word_vec = arts["type_vectorizer"]
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from scipy.sparse import hstack as _h
        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                   sublinear_tf=True, min_df=2, max_features=200000)
        pooled, labels_y = [], []
        for df in train_albums:
            cols = sp.resolve_columns(df)
            labels = sp.resolve_labels(df) if hasattr(sp, "resolve_labels") else                 __import__("train_models").resolve_labels(df)
            sub = df.reset_index(drop=True)
            for sid, grp in sub.groupby(labels["story_id"], sort=False):
                if sid == 'Noise':
                    continue
                pooled.append(" ".join(sp.caption_feature_text(v)
                                       for v in grp[cols["caption"]]))
                labels_y.append(str(grp[labels["story_type"]].iloc[0]))
        Xw = word_vec.transform(pooled)  # refit? No: fit_transform on train
        Xw = word_vec.fit_transform(pooled)
        Xc = char_vec.fit_transform(pooled)
        type_clf = LogisticRegression(max_iter=2000, C=4.0)
        type_clf.fit(_h([Xw, Xc]).tocsr(), labels_y)

        boundary = fit_boundary_model(train_albums, arts["type_vectorizer"])
        base_pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        base_pipe.__dict__.update({
            "type_vectorizer": word_vec, "type_model": type_clf,
            "type_char_vectorizer": char_vec,
            "boundary_vectorizer": arts["type_vectorizer"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
            "noise_model": arts["noise_model"], "prior_type": arts["prior"],
            "type_fallbacks_used": 0, "stage2_model": False, "burst_model": False,
            "boundary_model": boundary, "type_photo_vectorizer": None,
            "type_photo_model": None,
        })
        saved = {k: sp.DEFAULTS[k] for k in
                 ("learned_boundaries", "two_stage_keys", "delta_text_features",
                  "context_window_text", "noise_first")}
        sp.DEFAULTS["noise_first"] = True
        sp.DEFAULTS["context_window_text"] = True
        # per-arm stage-2 fits: 31-dim (lexicon) arms need delta ON during the
        # OOF fit; 28/26 arms need delta OFF. Fit one stage-2 per distinct
        # (delta, two_stage) combination used by the arms.
        stage2_by_key = {}
        for dk in (True, False):
            sp.DEFAULTS["delta_text_features"] = dk
            stage2_by_key[dk] = fit_stage2_model(train_albums, arts, base_pipe,
                                                 context=True)
        sp.DEFAULTS["delta_text_features"] = saved["delta_text_features"]
        for i in test_idx:
            p, album = albums[i]
            for arm, flags in GRID.items():
                sp.DEFAULTS.update(flags)
                base_pipe.stage2_model = stage2_by_key[flags.get("delta_text_features", False)]
                pred = base_pipe.process_album(album[INPUT_COLUMNS].copy())
                s = score_album(pred, album)
                per_arm[arm][Path(p).stem] = 100 * s["total"]
                seg_rows[arm].append(100 * s["segmentation"])
                hl_rows[arm].append(100 * s["highlights"])
        sp.DEFAULTS.update(saved)
        print(f"fold {f}: done", flush=True)

    base = per_arm["base_rule_2s26"]
    print(f"\nbase_rule_2s26 (= P5 shipped config): total={np.mean(list(base.values())):.2f}  "
          f"seg={np.mean(seg_rows['base_rule_2s26']):.2f}  hl={np.mean(hl_rows['base_rule_2s26']):.2f}")
    for arm in GRID:
        if arm == "base_rule_2s26":
            continue
        deltas = np.array([per_arm[arm][a] - base[a] for a in base])
        mean = float(deltas.mean())
        se = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
        print(f"{arm}: paired delta={mean:+.2f}  SE={se:.2f}  >2SE={mean > 2 * se}  "
              f"seg={np.mean(seg_rows[arm]):.2f}  hl={np.mean(hl_rows[arm]):.2f}  "
              f"adopt={mean > 2 * se and mean > 0.3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
