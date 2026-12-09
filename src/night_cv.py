"""Night CV: context-window text and delta-text features (US-013).

base        = staged artifact config (learned boundaries + noise-first +
              two-stage on new groupings)
ctx         = + context_window_text (per-photo text gains prev/next titles;
              stage-1 ranker and stage-2 OOF both retrain with context)
ctx_delta   = ctx + delta_text_features (stage-2 learns sibling-delta GIST
              tokens)

Adoption rule (written before measuring): an arm is adopted only if its
paired mean delta exceeds 2 × SE and > +0.3; the final composition gets one
confirmation run before replacing the staged artifact.

Usage:  .venv/Scripts/python.exe -I src/night_cv.py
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
from train_models import fit_artifacts, fit_stage2_model, fit_key_ranker  # noqa: E402

FLAGS = ["context_window_text", "delta_text_features"]
ARMS = {
    "base": {},
    "ctx": {"context_window_text": True},
    "ctx_delta": {"context_window_text": True, "delta_text_features": True},
}


def main() -> int:
    rotate = int(sys.argv[1]) if len(sys.argv) > 1 else 0  # confirmation runs use a rotation
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    paths = paths[rotate:] + paths[:rotate]
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    per_arm: dict[str, dict[str, float]] = {a: {} for a in ARMS}
    hl_rows: dict[str, list[float]] = {a: [] for a in ARMS}
    for f, test_idx in enumerate(np.array_split(np.arange(n), 5)):
        test_idx = list(test_idx)
        train_albums = [albums[i][1] for i in range(n) if i not in set(test_idx)]
        arts = fit_artifacts(train_albums)

        def build_pipe(stage2, key_vec=None, key_clf=None) -> sp.SolutionPipeline:
            pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
            pipe.__dict__.update({
                "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
                "count_model": arts["count_model"],
                "key_vectorizer": arts["key_vectorizer"] if key_vec is None else key_vec,
                "key_ranker": arts["key_ranker"] if key_clf is None else key_clf,
                "noise_vectorizer": arts["noise_vectorizer"], "noise_model": arts["noise_model"],
                "prior_type": arts["prior"], "type_fallbacks_used": 0,
                "stage2_model": stage2, "burst_model": None, "boundary_model": None,
            })
            return pipe

        base_pipe = build_pipe(None)
        arm_pipes: dict[str, sp.SolutionPipeline] = {}
        for arm, flags in ARMS.items():
            sp.DEFAULTS.update(flags)
            stage2 = fit_stage2_model(train_albums, arts, base_pipe,
                                      context=flags.get("context_window_text", False))
            pipe = build_pipe(stage2)
            if flags.get("context_window_text", False):
                kvec, kclf = fit_key_ranker(train_albums, context=True)
                pipe.key_vectorizer, pipe.key_ranker = kvec, kclf
            arm_pipes[arm] = pipe
        sp.DEFAULTS.update({k: False for k in FLAGS})

        for i in test_idx:
            p, album = albums[i]
            for arm, flags in ARMS.items():
                sp.DEFAULTS.update(flags)
                pred = arm_pipes[arm].process_album(album[INPUT_COLUMNS].copy())
                s = score_album(pred, album)
                per_arm[arm][Path(p).stem] = 100 * s["total"]
                hl_rows[arm].append(100 * s["highlights"])
        sp.DEFAULTS.update({k: False for k in FLAGS})
        print(f"fold {f}: done", flush=True)

    base = per_arm["base"]
    print(f"\nbase: mean_total={np.mean(list(base.values())):.2f}  "
          f"hl={np.mean(hl_rows['base']):.2f}")
    for arm in ("ctx", "ctx_delta"):
        deltas = np.array([per_arm[arm][a] - base[a] for a in base])
        mean = float(deltas.mean())
        se = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
        sig = mean > 2 * se and mean > 0.3
        print(f"{arm}: paired delta={mean:+.2f}  SE={se:.2f}  >2SE={mean > 2 * se}  "
              f"hl={np.mean(hl_rows[arm]):.2f}  adopt={sig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
