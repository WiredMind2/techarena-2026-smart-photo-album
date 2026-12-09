"""Type-voting diagnosis (Opus item 7): where do story_type errors live?

Per held-out album (GroupKFold(5)), bucket the type-error photos:
  noise_err      true story_id == "Noise" (truth "-" photos)
  well_matched   photo's predicted story matched a true story with IoU >= 0.5
  badly_matched  everything else (poor/no match — segmentation's fault)
If well_matched holds most errors, per-photo voting inside stories is worth
building; if badly_matched dominates, segmentation drives type accuracy.

Usage:  .venv/Scripts/python.exe -I src/type_error_diagnosis.py
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import INPUT_COLUMNS  # noqa: E402
from train_models import fit_artifacts  # noqa: E402

NOISE = "Noise"


def match_stories(true_ids: np.ndarray, pred_ids: np.ndarray, thr: float = 0.5) -> dict[str, str]:
    true_sets = {s: set(np.flatnonzero(true_ids == s)) for s in np.unique(true_ids) if s != NOISE}
    pred_sets = {s: set(np.flatnonzero(pred_ids == s)) for s in np.unique(pred_ids) if s != NOISE}
    if not true_sets or not pred_sets:
        return {}
    names_t, names_p = list(true_sets), list(pred_sets)
    iou = np.zeros((len(names_t), len(names_p)))
    for i, ts in enumerate(true_sets.values()):
        for j, ps in enumerate(pred_sets.values()):
            inter = len(ts & ps)
            if inter:
                iou[i, j] = inter / len(ts | ps)
    rows, cols = linear_sum_assignment(-iou)
    return {names_t[r]: names_p[c] for r, c in zip(rows, cols) if iou[r, c] >= thr}


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    buckets = {"noise_err": 0, "well_matched": 0, "badly_matched": 0}
    total_photos = 0
    errors_total = 0
    well_err_types: dict[str, int] = {}
    for f, test_idx in enumerate(np.array_split(np.arange(n), 5)):
        test_idx = list(test_idx)
        arts = fit_artifacts([albums[i][1] for i in range(n) if i not in set(test_idx)])
        pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        pipe.__dict__.update({
            "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
            "noise_model": arts["noise_model"], "prior_type": arts["prior"],
            "type_fallbacks_used": 0, "stage2_model": None,
        })
        saved = {k: sp.DEFAULTS[k] for k in ("serve_flattened_type_text", "two_stage_keys")}
        sp.DEFAULTS["serve_flattened_type_text"] = True
        sp.DEFAULTS["two_stage_keys"] = True
        for i in test_idx:
            p, album = albums[i]
            pred = pipe.process_album(album[INPUT_COLUMNS].copy())
            true_ids = album["story_id"].to_numpy(str)
            pred_ids = pred["story_id"].to_numpy(str)
            truth_type = album["story_type"].to_numpy(str)
            pred_type = pred["story_type"].to_numpy(str)
            err = truth_type != pred_type
            total_photos += len(album)
            errors_total += int(err.sum())

            match = match_stories(true_ids, pred_ids)
            pred_to_true = {v: k for k, v in match.items()}
            for j in np.flatnonzero(err):
                if true_ids[j] == NOISE:
                    buckets["noise_err"] += 1
                else:
                    p_sid = pred_ids[j]
                    t_sid = pred_to_true.get(p_sid)
                    if t_sid is not None:
                        buckets["well_matched"] += 1
                        pair = f"{truth_type[j]} -> {pred_type[j]}"
                        well_err_types[pair] = well_err_types.get(pair, 0) + 1
                    else:
                        buckets["badly_matched"] += 1
        sp.DEFAULTS.update(saved)
        print(f"fold {f}: done", flush=True)

    print(f"\nphotos={total_photos}  type_errors={errors_total} "
          f"({100 * errors_total / total_photos:.2f}% error rate)")
    print("error buckets:")
    for k, v in buckets.items():
        print(f"  {k}: {v} ({100 * v / max(errors_total, 1):.1f}% of errors)")
    print("\ntop confusion pairs within well-matched stories:")
    for pair, cnt in sorted(well_err_types.items(), key=lambda x: -x[1])[:10]:
        print(f"  {pair}: {cnt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
