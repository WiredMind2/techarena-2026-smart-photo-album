"""Measure the per-photo type-voting arm (paired GroupKFold, official scorer).

base  = shipped config (pooled story classifier, two-stage keys, min_size 4)
V     = type_photo_voting with a per-photo-trained classifier + soft vote

Adoption rule (written before measuring): adopt only if the paired mean
delta exceeds 2 × SE and > +0.3.

Usage:  .venv/Scripts/python.exe -I src/type_vote_cv.py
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
from train_models import (  # noqa: E402
    fit_artifacts, fit_type_photo_model,
)


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    per_arm: dict[str, dict[str, float]] = {"base": {}, "V_vote": {}}
    for f, test_idx in enumerate(np.array_split(np.arange(n), 5)):
        test_idx = list(test_idx)
        train_albums = [albums[i][1] for i in range(n) if i not in set(test_idx)]
        arts = fit_artifacts(train_albums)
        pvec, pclf = fit_type_photo_model(train_albums)

        base_pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        base_pipe.__dict__.update({
            "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
            "noise_model": arts["noise_model"], "prior_type": arts["prior"],
            "type_photo_vectorizer": None, "type_photo_model": None,
            "stage2_model": None, "type_fallbacks_used": 0,
        })
        vote_pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        vote_pipe.__dict__.update(dict(base_pipe.__dict__))
        vote_pipe.type_photo_vectorizer, vote_pipe.type_photo_model = pvec, pclf

        saved = {k: sp.DEFAULTS[k] for k in ("type_photo_voting", "serve_flattened_type_text", "two_stage_keys")}
        sp.DEFAULTS["serve_flattened_type_text"] = True
        sp.DEFAULTS["two_stage_keys"] = True
        for i in test_idx:
            p, album = albums[i]
            sp.DEFAULTS["type_photo_voting"] = False
            pred = base_pipe.process_album(album[INPUT_COLUMNS].copy())
            per_arm["base"][Path(p).stem] = 100 * score_album(pred, album)["total"]
            sp.DEFAULTS["type_photo_voting"] = True
            pred = vote_pipe.process_album(album[INPUT_COLUMNS].copy())
            per_arm["V_vote"][Path(p).stem] = 100 * score_album(pred, album)["total"]
        sp.DEFAULTS.update(saved)
        print(f"fold {f}: done", flush=True)

    base = per_arm["base"]
    deltas = np.array([per_arm["V_vote"][a] - base[a] for a in base])
    mean = float(deltas.mean())
    se = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
    print(f"\nbase: mean_total={np.mean(list(base.values())):.2f}")
    print(f"V_vote: paired delta={mean:+.2f}  SE={se:.2f}  >2SE={mean > 2 * se}  >0.3={mean > 0.3}")
    print("ADOPT" if (mean > 2 * se and mean > 0.3) else "KEEP base")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
