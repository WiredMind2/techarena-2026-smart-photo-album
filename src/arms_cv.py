"""Measure the fix-first arms with paired GroupKFold deltas (official scorer).

Arms vs the shipped config (base):
  A  serve_flattened_type_text=True   (fix the type train/serve text skew)
  C  A + redissolve_after_noise=True  (re-apply min_story_size after marking)
  D  C + noise_aware_keys=True        (key score *= 1 - P(noise))
Artifacts fit ONCE per fold (identical across arms — every arm is a serving
change).  Adoption rule (written before measuring): an arm is adopted only
if its paired mean delta exceeds 2 × SE; the final adopted composition gets
its own confirmation run before any submission.

Usage:  .venv/Scripts/python.exe -I src/arms_cv.py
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

ARMS = {
    "base": {},
    "A_skew_fix": {"serve_flattened_type_text": True},
    "C_redissolve": {"serve_flattened_type_text": True, "redissolve_after_noise": True},
    "D_noise_aware": {"serve_flattened_type_text": True, "redissolve_after_noise": True,
                      "noise_aware_keys": True},
}
FLAGS = ["serve_flattened_type_text", "redissolve_after_noise", "noise_aware_keys"]


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    per_arm: dict[str, dict[str, float]] = {a: {} for a in ARMS}
    per_metric: dict[str, dict[str, list[float]]] = {
        a: {"cat": [], "seg": [], "hl": []} for a in ARMS
    }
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
        saved = {k: sp.DEFAULTS[k] for k in FLAGS}
        for i in test_idx:
            p, album = albums[i]
            for arm, flags in ARMS.items():
                sp.DEFAULTS.update(flags)
                pred = pipe.process_album(album[INPUT_COLUMNS].copy())
                s = score_album(pred, album)
                per_arm[arm][Path(p).stem] = 100 * s["total"]
                per_metric[arm]["cat"].append(100 * s["story_type"])
                per_metric[arm]["seg"].append(100 * s["segmentation"])
                per_metric[arm]["hl"].append(100 * s["highlights"])
        sp.DEFAULTS.update(saved)
        print(f"fold {f}: done", flush=True)

    print("\n=== paired deltas vs base (GroupKFold(5), official scorer) ===")
    for arm in ARMS:
        if arm == "base":
            print(f"base: mean_total={np.mean(list(per_arm['base'].values())):.2f}")
            continue
        deltas = np.array([per_arm[arm][a] - per_arm["base"][a] for a in per_arm["base"]])
        mean = float(deltas.mean())
        se = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
        sig = mean > 2 * se
        print(f"{arm}: total_delta={mean:+.2f} (SE {se:.2f}, >2SE={sig})  "
              f"cat={np.mean(per_metric[arm]['cat']):.2f} seg={np.mean(per_metric[arm]['seg']):.2f} "
              f"hl={np.mean(per_metric[arm]['hl']):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
