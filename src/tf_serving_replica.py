"""Serving-exact replica gate: the WIRED pipeline vs the Lane T2 harness.

Per fold (GroupKFold(5), the lane's own partition):
  - fold-fitted arts + the fold's 32-column stage-2 (same refit recipe as
    src/train_stage2_tf32.py, on the fold's train albums);
  - held albums scored through the WIRED `process_album` with
    `pipe._tf_override` = the cross-fitted column for that album in the
    ordered view (the harness's serve-side source, `lane_t2_scores.pkl`);
  - per-album totals compared against `lane_t2_per_album.pkl` xfit_total.

A 40/40 match (|delta| < 1e-6) proves the wiring reproduces the gate that
measured +2.62.  Uses the override, not ONNX, by design: the ONNX runtime
path is validated separately (ORT 1.31.1 load check + score-level parity in
the build gates); mixing both here would confound wiring parity with
quantization noise.

Usage:  .venv/Scripts/python.exe -I -u src/tf_serving_replica.py
Writes: eval_out/tf_serving_replica.txt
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
from official_scorer import score_album, INPUT_COLUMNS  # noqa: E402
from train_models import fit_artifacts, fit_stage2_model  # noqa: E402


def _ordered_view(work: pd.DataFrame, cols: dict[str, str]):
    ts_ns, _v = sp._parse_timestamps(work[cols["timestamp"]])
    tie_col = next((c for c in work.columns
                    if sp._normalize_column(c) == "event id"), cols["caption"])
    tie_rank = np.argsort(
        np.array([sp._safe_str(v) for v in work[tie_col].tolist()], dtype=object),
        kind="stable").argsort()
    order = np.lexsort((tie_rank, ts_ns))
    return order, ts_ns


def _ts_ns_list(series) -> list[int]:
    ns, _v = sp._parse_timestamps(series)
    return [int(t) for t in ns]


def main() -> int:
    with open(ROOT / "eval_out" / "lane_t2_scores.pkl", "rb") as fh:
        table = pickle.load(fh)
    cf_by_album: dict[str, dict[int, float]] = {}
    for album, fold in table["fold_of_album"].items():
        raw_map = table["scores_by_model"][fold].get(album, {})
        ns_map: dict[int, float] = {}
        for k, v in raw_map.items():
            ns = int(pd.Timestamp(k).value) if isinstance(k, str) else int(k)
            if ns in ns_map:
                raise SystemExit(f"FAIL: duplicate ts key in {album}")
            ns_map[ns] = float(v)
        cf_by_album[album] = ns_map

    with open(ROOT / "eval_out" / "lane_t2_per_album.pkl", "rb") as fh:
        reference = {r["album"]: r for r in pickle.load(fh)["rows"]}

    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(Path(p).stem, pd.read_csv(p, sep="\t")) for p in paths]
    names = [s for s, _ in albums]
    folds = [names[i:i + 8] for i in range(0, 40, 8)]

    lines: list[str] = []
    n_ok = 0
    for f, held in enumerate(folds):
        train = [df for s, df in albums if s not in held]
        arts = fit_artifacts(train)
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

        cf = {s: cf_by_album[s] for s in names}
        original_matrix = pipe._stage2_feature_matrix

        def matrix_with_tf(ordered, cols, story_ids, photo_scores):
            base = original_matrix(ordered, cols, story_ids, photo_scores)
            ts = _ts_ns_list(ordered[cols["timestamp"]])
            # identify the album by content fingerprint (row count + ts tuple)
            key = (len(ordered), tuple(sorted(ts)))
            stem = FPMAP.get(key)
            if stem is None:
                raise SystemExit("FAIL: ordered frame did not fingerprint")
            ns_map = cf[stem]
            tf = np.zeros(len(ordered), dtype=float)
            misses = 0
            for j, ts in enumerate(_ts_ns_list(ordered[cols["timestamp"]])):
                v = ns_map.get(ts)
                if v is None:
                    # the harness's own rule: rows outside the fine-tune
                    # dataset (fold-grouping noise scope) carry 0.0
                    misses += 1
                    continue
                tf[j] = v
            if story_ids is not None:
                tf[np.asarray(story_ids) == sp.NOISE_ID] = 0.0
            if misses:
                print(f"  note: {stem}: {misses} rows outside the score table "
                      f"-> 0.0 (harness rule)")
            return np.hstack([base, tf.reshape(-1, 1)])

        FPMAP: dict[tuple[int, tuple[int, ...]], str] = {}
        for s, df in albums:
            cols = sp.resolve_columns(df)
            ts = _ts_ns_list(df[cols["timestamp"]])
            FPMAP[(len(df), tuple(sorted(ts)))] = s
        pipe._stage2_feature_matrix = matrix_with_tf

        clf = fit_stage2_model(train, arts, pipe)
        if getattr(clf, "n_features_in_", 0) != 32:
            raise SystemExit(f"FAIL: fold {f} stage-2 width "
                             f"{getattr(clf, 'n_features_in_', 0)} != 32")
        pipe.stage2_model = clf
        # restore the ORIGINAL 31-column builder: the held-album serving must
        # exercise the WIRED seam (base 31 + _tf_override -> tf32), not the
        # fit-time patched builder (which would double the column)
        pipe._stage2_feature_matrix = original_matrix

        for s in held:
            df = dict(albums)[s]
            work = df[INPUT_COLUMNS].copy()
            cols = sp.resolve_columns(work)
            order, ts_ns = _ordered_view(work, cols)
            ordered = work.iloc[order].reset_index(drop=True)
            ns_map = cf[s]
            tf = np.zeros(len(ordered), dtype=float)
            for j, ts in enumerate(_ts_ns_list(ordered[cols["timestamp"]])):
                tf[j] = ns_map.get(ts, 0.0)  # Noise rows -> 0.0, harness rule
            pipe._tf_override = tf
            pred = pipe.process_album(work)
            pipe._tf_override = None
            if pipe.stage2_path != "tf32":
                raise SystemExit(f"FAIL: {s} served via {pipe.stage2_path}, "
                                 f"expected tf32")
            sc = score_album(pred, df)
            got = 100 * sc["total"]
            want = float(reference[s]["xfit_total"])
            ok = abs(got - want) < 1e-6
            n_ok += int(ok)
            lines.append(f"{s}: replica {got:.8f} vs harness {want:.8f} "
                         f"{'OK' if ok else 'MISMATCH'}")
    lines.insert(0, f"replica match: {n_ok}/40 albums (|delta| < 1e-6)")
    out = ROOT / "eval_out" / "tf_serving_replica.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"... {n_ok}/40 OK" if len(lines) > 12 else "")
    return 0 if n_ok == 40 else 1


if __name__ == "__main__":
    raise SystemExit(main())
