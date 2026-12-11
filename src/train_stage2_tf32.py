"""Refit stage-2 as the 32-column primary (US-015, Lane T2 recipe).

Standard `fit_stage2_model` machinery (inner-OOF stage-1, in-story rows,
fixed HGB hyperparameters) over a 32-column matrix: the shipped 31-column
base + the cross-fitted transformer column from `eval_out/lane_t2_scores.pkl`
(album A's scores come ONLY from the fold model that excluded A).

Join contract (asserted, no silent zeros):
- keyed by parsed int64-ns timestamps on both sides;
- per-album ts uniqueness asserted (the harness's fingerprint rule);
- every NON-NOISE ordered row must join the cross-fitted map — any miss is
  a hard failure;
- Noise rows carry 0.0 (the parity check pinned 5,402 = the Noise rows);
- the album identity inside the patched builder comes from a content
  fingerprint (row count + full sorted-ts tuple), never from frame attrs.

Serving distribution match: training rows carry cross-fitted (OOF) scores;
serve rows carry the final all-40 model's scores on unseen albums — OOF-like
by construction.

Usage:  .venv/Scripts/python.exe -I src/train_stage2_tf32.py
Writes: pipeline_data/stage2_model.pkl (32-col; the 31-col fallback was
staged as stage2_model_fallback.pkl before this run).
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
    with open(ROOT / "eval_out" / "lane_t2_scores.pkl", "rb") as fh:
        table = pickle.load(fh)
    scores_by_model = table["scores_by_model"]
    fold_of_album = table["fold_of_album"]

    # ns-keyed cross-fitted map per album; ts keys parsed per element
    cf_by_album: dict[str, dict[int, float]] = {}
    for album, fold in fold_of_album.items():
        raw_map = scores_by_model[fold].get(album, {})
        ns_map: dict[int, float] = {}
        for k, v in raw_map.items():
            if isinstance(k, str):
                ns = int(pd.Timestamp(k).value)
            elif isinstance(k, (int, np.integer)):
                ns = int(k)
            else:
                raise SystemExit(f"FAIL: unexpected ts key type {type(k)} in {album}")
            if ns in ns_map:
                raise SystemExit(f"FAIL: duplicate ts key in {album}")
            ns_map[ns] = float(v)
        cf_by_album[album] = ns_map
    print(f"cross-fitted maps: {len(cf_by_album)} albums, "
          f"rows total {sum(len(m) for m in cf_by_album.values())}")

    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [pd.read_csv(p, sep="\t") for p in paths]
    stems = [Path(p).stem for p in paths]

    # content fingerprint per album: (row count, full sorted-ts tuple)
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
        key = (len(ordered), tuple(sorted(ts)))
        stem = FP.get(key)
        if stem is None:
            raise SystemExit("FAIL: ordered frame did not fingerprint to an album")
        ns_map = cf_by_album[stem]
        tf = np.zeros(len(ordered), dtype=float)
        misses = 0
        for j, sid in enumerate(story_ids):
            if sid == sp.NOISE_ID:
                continue
            v = ns_map.get(ts[j])
            if v is None:
                misses += 1
                continue
            tf[j] = v
        if misses:
            raise SystemExit(f"FAIL: {misses} non-noise rows of {stem} did not "
                             f"join the cross-fitted map (silent-zero risk)")
        return np.hstack([base, tf.reshape(-1, 1)])

    pipe._stage2_feature_matrix = matrix_with_tf

    clf = fit_stage2_model(albums, arts, pipe)
    w = getattr(clf, "n_features_in_", 0)
    print(f"trained stage-2: n_features_in_={w}")
    if w != 32:
        raise SystemExit(f"FAIL: expected 32 features, got {w}")
    with open(ROOT / "pipeline_data" / "stage2_model.pkl", "wb") as fh:
        pickle.dump(clf, fh)
    print("saved pipeline_data/stage2_model.pkl (32-col primary); fallback "
          "staged earlier as stage2_model_fallback.pkl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
