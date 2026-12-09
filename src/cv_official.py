"""Honest GroupKFold-by-album CV scored with the OFFICIAL scorer.

5 folds over the 40 train albums: fit every artifact on 32, score the 8
held-out albums with kit_dl/local_score.py's own score_album.  No album
contributes to its own evaluation.

Usage:  .venv/Scripts/python.exe -I src/cv_official.py
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import score_album, INPUT_COLUMNS  # noqa: E402
from train_models import fit_artifacts  # noqa: E402


def main() -> int:
    no_noise = "--no-noise" in sys.argv
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)
    k = 5
    folds = [np.array_split(np.arange(n), k)]
    rows = []
    for f, test_idx in enumerate(folds[0]):
        test_idx = list(test_idx)
        train_idx = [i for i in range(n) if i not in set(test_idx)]
        train_albums = [albums[i][1] for i in train_idx]
        arts = fit_artifacts(train_albums)

        pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        pipe.__dict__.update({
            "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"],
            "noise_vectorizer": None if no_noise else arts["noise_vectorizer"],
            "noise_model": None if no_noise else arts["noise_model"],
            "prior_type": arts["prior"],
            "type_fallbacks_used": 0,
        })

        for i in test_idx:
            p, album = albums[i]
            pred = pipe.process_album(album[INPUT_COLUMNS].copy())
            s = score_album(pred, album)
            rows.append({"album": Path(p).stem, "fold": f,
                         "story_type": 100 * s["story_type"],
                         "segmentation": 100 * s["segmentation"],
                         "highlights": 100 * s["highlights"],
                         "total": 100 * s["total"]})

        print(f"fold {f}: done ({len(test_idx)} held-out albums)", flush=True)

    df = pd.DataFrame(rows)
    print(f"\n=== GroupKFold(5) by album — official scorer{' (no noise model)' if no_noise else ''} ===")
    for col in ("story_type", "segmentation", "highlights", "total"):
        print(f"{col}: mean={df[col].mean():.2f} std={df[col].std():.2f}")
    print(f"albums evaluated: {len(df)}")
    out = ROOT / "eval_out" / "cv_official_results.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print("per-album rows:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
