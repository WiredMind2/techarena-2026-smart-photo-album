"""GroupKFold-by-album evaluation harness.

Reports the mean of per-album scores (the brief's protocol) — never pooled
photos.  Model fitting happens inside each fold (train on held-out
albums' complements) so no album leaks into its own evaluation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from solution_pipeline import SolutionPipeline  # noqa: E402
from local_scorer import score_album  # noqa: E402


def _folds(n: int, k: int) -> list[tuple[list[int], list[int]]]:
    idx = np.arange(n)
    groups = np.array_split(idx, k)
    folds = []
    for g in groups:
        test = g.tolist()
        train = [i for i in idx if i not in set(test)]
        folds.append((train, test))
    return folds


def run_cv(albums: list[pd.DataFrame], k: int = 5, fit_fn=None, id_col: str = "event_id") -> dict:
    """`fit_fn(train_albums) -> dict of fitted artifacts` or None for heuristics."""
    rows = []
    for train_idx, test_idx in _folds(len(albums), min(k, len(albums))):
        artifacts = fit_fn([albums[i] for i in train_idx]) if fit_fn else None
        for i in test_idx:
            album = albums[i]
            labelled = album.drop(
                columns=["story_id", "story_type", "key_photo"], errors="ignore"
            )
            sp = SolutionPipeline()
            if artifacts:
                for attr in (
                    "type_vectorizer", "type_model", "count_model",
                    "key_vectorizer", "key_ranker",
                    "noise_vectorizer", "noise_model", "prior_type",
                ):
                    key = "prior" if attr == "prior_type" else attr
                    setattr(sp, attr, artifacts.get(key))
            else:
                # Heuristic fold: neutralize anything the constructor loaded
                # from the repo's pipeline_data/ (would leak post-kit).
                sp.type_vectorizer = sp.type_model = None
                sp.count_model = sp.key_ranker = None
                sp.prior_type = None
            pred = sp.process_album(labelled)
            s = score_album(album, pred, id_col=id_col)
            rows.append({"album": i, **s})
    report = {
        "n_albums": len(albums),
        "folds": k,
        "mean_categorization": float(np.mean([r["categorization"] for r in rows])),
        "mean_division": float(np.mean([r["division"] for r in rows])),
        "mean_key_f1": float(np.mean([r["key_f1"] for r in rows])),
        "mean_total": float(np.mean([r["total"] for r in rows])),
        "std_total": float(np.std([r["total"] for r in rows])),
        "per_album": rows,
    }
    return report


def print_report(report: dict) -> None:
    print(f"albums={report['n_albums']}  folds={report['folds']}")
    print(
        f"cat={report['mean_categorization']:.3f}  div={report['mean_division']:.3f}  "
        f"key_f1={report['mean_key_f1']:.3f}  TOTAL={report['mean_total']:.1f} "
        f"(±{report['std_total']:.1f})"
    )


if __name__ == "__main__":
    from src.synth_data import make_album_set  # noqa: E402

    albums = make_album_set(n_albums=5, seed=42)
    print_report(run_cv(albums, k=5))
