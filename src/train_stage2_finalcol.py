"""Refit stage-2 as the 32-column primary on the FINAL model's own column
(US-015, the re-gated configuration).

The re-gate (eval_out/tf_final_column_regate.txt: +0.965 +/- 0.252, 3.8
sigma, 5/5 folds) measured exactly this configuration: stage-2 trained on
(base + the final int8 model's column), served with the same column — train
and serve identical by construction.  The earlier cross-fitted refit
(train_stage2_tf32.py) measured a stage-2 calibrated on FOLD-model scores;
the final model's scores correlate 0.65 with those (serve_equivalence) and
cost -1.66 end-to-end, so the final-column refit replaces it.

Join contract: the final column covers every row (computed by the shipped
ORT path itself), keyed by int64-ns ts; Noise rows carry 0.0 at serve.

Usage:  .venv/Scripts/python.exe -I src/train_stage2_finalcol.py
Writes: pipeline_data/stage2_model.pkl (32-col; fallback unchanged).
"""

from __future__ import annotations

import glob
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from train_models import fit_artifacts, fit_stage2_model  # noqa: E402


def _ts_ns_list(series) -> list[int]:
    ns, _v = sp._parse_timestamps(series)
    return [int(t) for t in ns]


def main() -> int:
    with open(ROOT / "eval_out" / "tf_final_column.pkl", "rb") as fh:
        final_col = pickle.load(fh)
    print(f"final column: {len(final_col)} albums, "
          f"rows total {sum(len(m) for m in final_col.values())}")

    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [pd.read_csv(p, sep="\t") for p in paths]
    stems = [Path(p).stem for p in paths]

    FP: dict[tuple[int, tuple[int, ...]], str] = {}
    for df, stem in zip(albums, stems):
        cols = sp.resolve_columns(df)
        ts = _ts_ns_list(df[cols["timestamp"]])
        key = (len(df), tuple(sorted(ts)))
        if key in FP:
            raise SystemExit("FAIL: album fingerprints are not unique")
        FP[key] = stem

    arts = fit_artifacts(albums)
    pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
    pipe.__dict__.update({
        "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
        "type_char_vectorizer": arts.get("type_char_vectorizer"),
        "boundary_vectorizer": arts["type_vectorizer"],
        "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
        "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
        "noise_model": arts["noise_model"], "prior_type": arts["prior"],
        "type_fallbacks_used": 0, "stage2_model": False, "burst_model": False,
        "boundary_model": False, "type_photo_vectorizer": None,
        "type_photo_model": None,
    })

    original_matrix = pipe._stage2_feature_matrix

    def matrix_with_tf(ordered, cols, story_ids, photo_scores):
        base = original_matrix(ordered, cols, story_ids, photo_scores)
        ts = _ts_ns_list(ordered[cols["timestamp"]])
        stem = FP.get((len(ordered), tuple(sorted(ts))))
        if stem is None:
            raise SystemExit("FAIL: ordered frame did not fingerprint to an album")
        ns_map = final_col[stem]
        tf = np.array([ns_map.get(t, 0.0) for t in ts], dtype=float)
        if story_ids is not None:
            tf[np.asarray(story_ids) == sp.NOISE_ID] = 0.0
        return np.hstack([base, tf.reshape(-1, 1)])

    pipe._stage2_feature_matrix = matrix_with_tf

    clf = fit_stage2_model(albums, arts, pipe)
    w = getattr(clf, "n_features_in_", 0)
    print(f"trained stage-2: n_features_in_={w}")
    if w != 32:
        raise SystemExit(f"FAIL: expected 32 features, got {w}")
    with open(ROOT / "pipeline_data" / "stage2_model.pkl", "wb") as fh:
        pickle.dump(clf, fh)
    print("saved pipeline_data/stage2_model.pkl (32-col, final-column refit); "
          "fallback unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
