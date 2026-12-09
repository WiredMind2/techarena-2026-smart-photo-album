"""Sweep the global key-count multiplier with paired GroupKFold deltas.

One fold loop, all multipliers evaluated on the SAME fold models and the
SAME held-out albums; paired mean deltas vs mult=1.0 with the SE of the
paired differences.  Adoption rule (US-008, written before measuring):
adopt a multiplier only if its paired mean delta exceeds 2 × SE.

Usage:  .venv/Scripts/python.exe -I src/count_sweep.py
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

MULTIPLIERS = [0.6, 0.8, 1.0, 1.2, 1.5, 2.0]


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)
    k = 5
    test_folds = np.array_split(np.arange(n), k)

    per_mult: dict[float, dict[str, float]] = {m: {} for m in MULTIPLIERS}
    for f, test_idx in enumerate(test_folds):
        test_idx = list(test_idx)
        train_idx = [i for i in range(n) if i not in set(test_idx)]
        arts = fit_artifacts([albums[i][1] for i in train_idx])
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
            for m in MULTIPLIERS:
                sp.DEFAULTS["key_count_mult"] = m
                pred = pipe.process_album(album[INPUT_COLUMNS].copy())
                s = score_album(pred, album)
                per_mult[m][Path(p).stem] = 100 * s["total"]
        print(f"fold {f}: done", flush=True)
    sp.DEFAULTS["key_count_mult"] = 1.0

    base = per_mult[1.0]
    print("\n=== paired deltas vs mult=1.0 (GroupKFold(5), official scorer) ===")
    best = (1.0, 0.0, 0.0)
    for m in MULTIPLIERS:
        if m == 1.0:
            print(f"mult={m}: mean_total={np.mean(list(base.values())):.2f} (reference)")
            continue
        deltas = np.array([per_mult[m][a] - base[a] for a in base])
        mean, se = float(deltas.mean()), float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
        sig = mean > 2 * se
        print(f"mult={m}: mean_delta={mean:+.2f}  SE={se:.2f}  significant(>2SE)={sig}")
        if sig and mean > best[1]:
            best = (m, mean, se)
    print(f"\nADOPT: mult={best[0]}" if best[1] > 0 else "\nADOPT: none (keep mult=1.0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
