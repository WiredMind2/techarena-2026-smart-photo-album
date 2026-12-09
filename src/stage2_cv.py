"""Two-stage key ranker: paired GroupKFold validation (US-009 item 6).

base  = shipped config (min_size 4, flattened type text, stage-1 ranker)
S     = two_stage_keys with an OOF-trained stage-2 HGB (fixed hyperparameters)

Adoption rule (written before measuring): adopt only if total paired delta
> 2 SE AND highlights delta > 0 in at least 4 of 5 folds.

Usage:  .venv/Scripts/python.exe -I src/stage2_cv.py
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

    per_arm: dict[str, dict[str, float]] = {"base": {}, "S_two_stage": {}}
    hl_deltas_per_fold = []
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
            "type_fallbacks_used": 0, "stage2_model": None,
        })
        stage2 = fit_stage2_model(train_albums, arts, pipe)
        pipe_stage2 = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        pipe_stage2.__dict__.update(dict(pipe.__dict__))
        pipe_stage2.stage2_model = stage2

        saved = {k: sp.DEFAULTS[k] for k in ("two_stage_keys", "serve_flattened_type_text")}
        sp.DEFAULTS["serve_flattened_type_text"] = True  # correctness fix in both arms
        fold_hl = {"base": [], "S": []}
        for i in test_idx:
            p, album = albums[i]
            sp.DEFAULTS["two_stage_keys"] = False
            pred = pipe.process_album(album[INPUT_COLUMNS].copy())
            s0 = score_album(pred, album)
            per_arm["base"][Path(p).stem] = 100 * s0["total"]
            fold_hl["base"].append(100 * s0["highlights"])

            sp.DEFAULTS["two_stage_keys"] = True
            pred = pipe_stage2.process_album(album[INPUT_COLUMNS].copy())
            s1 = score_album(pred, album)
            per_arm["S_two_stage"][Path(p).stem] = 100 * s1["total"]
            fold_hl["S"].append(100 * s1["highlights"])
        hl_deltas_per_fold.append(np.mean(fold_hl["S"]) - np.mean(fold_hl["base"]))
        sp.DEFAULTS.update(saved)
        print(f"fold {f}: done (hl delta {hl_deltas_per_fold[-1]:+.2f})", flush=True)

    base = per_arm["base"]
    deltas = np.array([per_arm["S_two_stage"][a] - base[a] for a in base])
    mean = float(deltas.mean())
    se = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
    hl_pos_folds = sum(1 for d in hl_deltas_per_fold if d > 0)
    print(f"\nbase: mean_total={np.mean(list(base.values())):.2f}")
    print(f"S_two_stage: paired delta={mean:+.2f}  SE={se:.2f}  >2SE={mean > 2 * se}  "
          f"hl>0 in {hl_pos_folds}/5 folds")
    print("ADOPT" if (mean > 2 * se and hl_pos_folds >= 4) else "KEEP base")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
