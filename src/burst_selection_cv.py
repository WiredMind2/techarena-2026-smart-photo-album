"""Burst-hierarchical selection: paired GroupKFold validation (US-011).

base  = shipped config (two-stage per-photo ranker, per-story counts)
B     = burst_selection (burst keyness HGB + top-k bursts per story +
        last-in-burst shot rule)

Adoption rule (written before measuring): adopt only if the paired mean
delta exceeds 2 × SE.

Usage:  .venv/Scripts/python.exe -I src/burst_selection_cv.py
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
from train_models import fit_artifacts, fit_burst_model  # noqa: E402


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    per_arm: dict[str, dict[str, float]] = {"base": {}, "B_burst": {}}
    for f, test_idx in enumerate(np.array_split(np.arange(n), 5)):
        test_idx = list(test_idx)
        train_albums = [albums[i][1] for i in range(n) if i not in set(test_idx)]
        arts = fit_artifacts(train_albums)
        pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        pipe.__dict__.update({
            "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
            "noise_model": arts["noise_model"], "prior_type": arts["prior"],
            "type_fallbacks_used": 0, "stage2_model": None, "burst_model": None,
        })
        burst_model = fit_burst_model(train_albums, pipe)
        pipe_burst = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        pipe_burst.__dict__.update(dict(pipe.__dict__))
        pipe_burst.burst_model = burst_model

        saved = {k: sp.DEFAULTS[k] for k in ("burst_selection", "two_stage_keys", "serve_flattened_type_text")}
        sp.DEFAULTS["serve_flattened_type_text"] = True
        sp.DEFAULTS["two_stage_keys"] = True
        for i in test_idx:
            p, album = albums[i]
            sp.DEFAULTS["burst_selection"] = False
            pred = pipe.process_album(album[INPUT_COLUMNS].copy())
            per_arm["base"][Path(p).stem] = 100 * score_album(pred, album)["total"]
            sp.DEFAULTS["burst_selection"] = True
            pred = pipe_burst.process_album(album[INPUT_COLUMNS].copy())
            per_arm["B_burst"][Path(p).stem] = 100 * score_album(pred, album)["total"]
        sp.DEFAULTS.update(saved)
        print(f"fold {f}: done", flush=True)

    base = per_arm["base"]
    deltas = np.array([per_arm["B_burst"][a] - base[a] for a in base])
    mean = float(deltas.mean())
    se = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
    print(f"\nbase: mean_total={np.mean(list(base.values())):.2f}")
    print(f"B_burst: paired delta={mean:+.2f}  SE={se:.2f}  >2SE={mean > 2 * se}")
    print("ADOPT" if mean > 2 * se else "KEEP base")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
