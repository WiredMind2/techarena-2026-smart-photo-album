"""Paired GroupKFold validation: min_story_size 3 vs 4 (full pipeline).

Adoption rule (written before measuring): adopt 4 only if the paired mean
delta exceeds 2 × SE.

Usage:  .venv/Scripts/python.exe -I src/validate_min_story_size.py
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

SIZES = [3, 4]


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)
    per_size: dict[int, dict[str, float]] = {s: {} for s in SIZES}
    for f, test_idx in enumerate(np.array_split(np.arange(n), 5)):
        test_idx = list(test_idx)
        arts = fit_artifacts([albums[i][1] for i in range(n) if i not in set(test_idx)])
        pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        pipe.__dict__.update({
            "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
            "noise_model": arts["noise_model"], "prior_type": arts["prior"],
            "type_fallbacks_used": 0,
        })
        for i in test_idx:
            p, album = albums[i]
            for s in SIZES:
                sp.DEFAULTS["min_story_size"] = s
                pred = pipe.process_album(album[INPUT_COLUMNS].copy())
                sc = score_album(pred, album)
                per_size[s][Path(p).stem] = 100 * sc["total"]
        print(f"fold {f}: done", flush=True)
    sp.DEFAULTS["min_story_size"] = 3

    base = per_size[3]
    deltas = np.array([per_size[4][a] - base[a] for a in base])
    mean, se = float(deltas.mean()), float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
    print(f"\nmin_story_size=3: mean_total={np.mean(list(base.values())):.2f}")
    print(f"min_story_size=4: paired delta={mean:+.2f}  SE={se:.2f}  significant(>2SE)={mean > 2 * se}")
    print("ADOPT 4" if mean > 2 * se else "KEEP 3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
