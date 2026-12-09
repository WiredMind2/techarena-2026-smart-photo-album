"""Measure the Dice-optimal key selection arm (paired GroupKFold, official scorer).

base = shipped config (min_size 4, flattened type text, per-story counts,
       balanced-class ranker)
E    = dice_optimal_keys + ranker fit WITHOUT class_weight (calibrated p)

Adoption rule (written before measuring): adopt E only if the paired mean
delta exceeds 2 × SE.

Usage:  .venv/Scripts/python.exe -I src/dice_cv.py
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
from train_models import fit_artifacts, fit_key_ranker  # noqa: E402


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    per_arm: dict[str, dict[str, float]] = {"base": {}, "E_dice": {}}
    for f, test_idx in enumerate(np.array_split(np.arange(n), 5)):
        test_idx = list(test_idx)
        train_albums = [albums[i][1] for i in range(n) if i not in set(test_idx)]
        arts = fit_artifacts(train_albums)  # balanced ranker for base
        kvec_u, kclf_u = fit_key_ranker(train_albums, class_weight=None)  # calibrated for E

        base_pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        base_pipe.__dict__.update({
            "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
            "noise_model": arts["noise_model"], "prior_type": arts["prior"],
            "type_fallbacks_used": 0,
        })
        dice_pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        dice_pipe.__dict__.update(dict(base_pipe.__dict__))
        dice_pipe.key_vectorizer, dice_pipe.key_ranker = kvec_u, kclf_u

        saved_flags = {k: sp.DEFAULTS[k] for k in ("dice_optimal_keys", "serve_flattened_type_text")}
        sp.DEFAULTS["serve_flattened_type_text"] = True  # correctness fix in both arms
        for i in test_idx:
            p, album = albums[i]
            sp.DEFAULTS["dice_optimal_keys"] = False
            pred = base_pipe.process_album(album[INPUT_COLUMNS].copy())
            per_arm["base"][Path(p).stem] = 100 * score_album(pred, album)["total"]
            sp.DEFAULTS["dice_optimal_keys"] = True
            pred = dice_pipe.process_album(album[INPUT_COLUMNS].copy())
            per_arm["E_dice"][Path(p).stem] = 100 * score_album(pred, album)["total"]
        sp.DEFAULTS.update(saved_flags)
        print(f"fold {f}: done", flush=True)

    base = per_arm["base"]
    deltas = np.array([per_arm["E_dice"][a] - base[a] for a in base])
    mean = float(deltas.mean())
    se = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
    print(f"\nbase: mean_total={np.mean(list(base.values())):.2f}")
    print(f"E_dice: paired delta={mean:+.2f}  SE={se:.2f}  significant(>2SE)={mean > 2 * se}")
    print("ADOPT E" if mean > 2 * se else "KEEP base")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
