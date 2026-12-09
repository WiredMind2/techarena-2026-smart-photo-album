"""Final pre-submission CV: does the two-stage ranker add on top of the
adopted learned boundaries?

base = learned boundaries + noise-first + stage-1 key selection (the
       CV-validated +7.44 state)
S    = base + two_stage_keys (stage-2 refit per fold on the NEW
       segmentation groupings)

Adoption rule (written before measuring): adopt for submission only if the
paired mean delta exceeds 2 × SE.

Usage:  .venv/Scripts/python.exe -I src/final_cv.py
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
from train_models import fit_artifacts, fit_stage2_model  # noqa: E402


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    per_arm: dict[str, dict[str, float]] = {"base": {}, "S": {}}
    metric_rows = {a: [] for a in per_arm}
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
            "boundary_model": None,
        })
        # stage-2 refit per fold: with learned_boundaries/noise_first ON, the
        # OOF training uses the NEW segmentation groupings.
        stage2 = fit_stage2_model(train_albums, arts, pipe)
        pipe_stage2 = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        pipe_stage2.__dict__.update(dict(pipe.__dict__))
        pipe_stage2.stage2_model = stage2

        saved = {k: sp.DEFAULTS[k] for k in ("two_stage_keys", "serve_flattened_type_text")}
        sp.DEFAULTS["serve_flattened_type_text"] = True
        for i in test_idx:
            p, album = albums[i]
            sp.DEFAULTS["two_stage_keys"] = False
            pred = pipe.process_album(album[INPUT_COLUMNS].copy())
            s0 = score_album(pred, album)
            per_arm["base"][Path(p).stem] = 100 * s0["total"]
            metric_rows["base"].append((100 * s0["story_type"], 100 * s0["segmentation"],
                                        100 * s0["highlights"]))
            sp.DEFAULTS["two_stage_keys"] = True
            pred = pipe_stage2.process_album(album[INPUT_COLUMNS].copy())
            s1 = score_album(pred, album)
            per_arm["S"][Path(p).stem] = 100 * s1["total"]
            metric_rows["S"].append((100 * s1["story_type"], 100 * s1["segmentation"],
                                     100 * s1["highlights"]))
        sp.DEFAULTS.update(saved)
        print(f"fold {f}: done", flush=True)

    base = per_arm["base"]
    print(f"\nbase: mean_total={np.mean(list(base.values())):.2f}")
    for arm in ("S",):
        deltas = np.array([per_arm[arm][a] - base[a] for a in base])
        mean = float(deltas.mean())
        se = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
        cat = np.mean([m[0] for m in metric_rows[arm]])
        seg = np.mean([m[1] for m in metric_rows[arm]])
        hl = np.mean([m[2] for m in metric_rows[arm]])
        print(f"{arm}: paired delta={mean:+.2f}  SE={se:.2f}  >2SE={mean > 2 * se}  "
              f"cat={cat:.2f} seg={seg:.2f} hl={hl:.2f}")
        if mean > 2 * se:
            print("ADOPT two-stage on new groupings")
        else:
            print("KEEP stage-1 selection (ship the +7.44 state as measured)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
