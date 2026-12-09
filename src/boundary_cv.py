"""E2 learned boundary model + noise-first: paired GroupKFold validation.

base      = shipped config (rule-based segmentation, noise marked after)
L(x)      = learned_boundaries + noise_first, link threshold x
            (boundary HGB fit per fold on the outer-train albums)

Adoption rule (written before measuring): adopt a threshold only if the
paired mean delta exceeds 2 × SE and > +0.3.

Usage:  .venv/Scripts/python.exe -I src/boundary_cv.py [0.5 0.35 0.65]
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
from train_models import fit_artifacts, fit_boundary_model  # noqa: E402

THRESHOLDS = [0.5, 0.35, 0.65]


def main() -> int:
    thresholds = [float(a) for a in sys.argv[1:]] or THRESHOLDS
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    per_arm: dict[str, dict[str, float]] = {"base": {f"L{t}": {} for t in thresholds}}
    per_arm = {"base": {}, **{f"L{t}": {} for t in thresholds}}
    seg_rows = {arm: [] for arm in per_arm}
    for f, test_idx in enumerate(np.array_split(np.arange(n), 5)):
        test_idx = list(test_idx)
        train_albums = [albums[i][1] for i in range(n) if i not in set(test_idx)]
        arts = fit_artifacts(train_albums)
        boundary = fit_boundary_model(train_albums, arts["type_vectorizer"])
        pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        pipe.__dict__.update({
            "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
            "noise_model": arts["noise_model"], "prior_type": arts["prior"],
            "type_fallbacks_used": 0, "stage2_model": None, "burst_model": None,
            "boundary_model": boundary,
        })
        saved = {k: sp.DEFAULTS[k] for k in ("learned_boundaries", "noise_first", "boundary_threshold")}
        for i in test_idx:
            p, album = albums[i]
            sp.DEFAULTS.update({"learned_boundaries": False, "noise_first": False})
            pred = pipe.process_album(album[INPUT_COLUMNS].copy())
            s0 = score_album(pred, album)
            per_arm["base"][Path(p).stem] = 100 * s0["total"]
            seg_rows["base"].append(100 * s0["segmentation"])
            for t in thresholds:
                sp.DEFAULTS.update({"learned_boundaries": True, "noise_first": True,
                                    "boundary_threshold": t})
                pred = pipe.process_album(album[INPUT_COLUMNS].copy())
                s1 = score_album(pred, album)
                per_arm[f"L{t}"][Path(p).stem] = 100 * s1["total"]
                seg_rows[f"L{t}"].append(100 * s1["segmentation"])
        sp.DEFAULTS.update(saved)
        print(f"fold {f}: done", flush=True)

    base = per_arm["base"]
    print(f"\nbase: mean_total={np.mean(list(base.values())):.2f}  "
          f"seg={np.mean(seg_rows['base']):.2f}")
    best = (None, 0.0, 0.0)
    for t in thresholds:
        arm = f"L{t}"
        deltas = np.array([per_arm[arm][a] - base[a] for a in base])
        mean = float(deltas.mean())
        se = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
        sig = mean > 2 * se and mean > 0.3
        print(f"{arm}: paired delta={mean:+.2f}  SE={se:.2f}  >2SE={mean > 2 * se}  "
              f"seg={np.mean(seg_rows[arm]):.2f}  adopt={sig}")
        if sig and mean > best[1]:
            best = (t, mean, se)
    if best[0] is not None:
        print(f"\nADOPT threshold={best[0]} (predicted total delta +{best[1]:.2f})")
    else:
        print("\nKEEP base (no threshold clears the bar)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
