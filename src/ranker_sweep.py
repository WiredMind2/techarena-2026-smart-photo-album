"""Sweep key-ranker regularization with paired GroupKFold deltas.

The expensive fits (type/count/noise) happen ONCE per fold; only the key
ranker refits per config.  Paired mean deltas vs the shipped config
(C=4.0, min_df=2) with the SE of paired differences.  Adoption rule
(written before measuring): adopt a config only if its paired mean delta
exceeds 2 × SE.

Usage:  .venv/Scripts/python.exe -I src/ranker_sweep.py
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
    fit_type_model, fit_count_model, fit_noise_model, fit_key_ranker,
)

CONFIGS = [(4.0, 2), (1.0, 2), (16.0, 2), (4.0, 3), (4.0, 5), (1.0, 5)]


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)
    k = 5
    test_folds = np.array_split(np.arange(n), k)

    per_cfg: dict[tuple, dict[str, float]] = {cfg: {} for cfg in CONFIGS}
    for f, test_idx in enumerate(test_folds):
        test_idx = list(test_idx)
        train_albums = [albums[i][1] for i in range(n) if i not in set(test_idx)]
        # Expensive fits once per fold; only the key ranker varies by config.
        vec, clf, prior = fit_type_model(train_albums)
        count_reg = fit_count_model(train_albums)
        noise_vec, noise_model = fit_noise_model(train_albums)
        pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        pipe.__dict__.update({
            "type_vectorizer": vec, "type_model": clf,
            "count_model": count_reg, "noise_vectorizer": noise_vec,
            "noise_model": noise_model, "prior_type": prior,
            "type_fallbacks_used": 0,
            "key_vectorizer": None, "key_ranker": None,
        })
        for cfg in CONFIGS:
            kvec, kclf = fit_key_ranker(train_albums, c=cfg[0], min_df=cfg[1])
            pipe.key_vectorizer, pipe.key_ranker = kvec, kclf
            for i in test_idx:
                p, album = albums[i]
                pred = pipe.process_album(album[INPUT_COLUMNS].copy())
                s = score_album(pred, album)
                per_cfg[cfg][Path(p).stem] = 100 * s["total"]
        print(f"fold {f}: done", flush=True)

    base = per_cfg[CONFIGS[0]]
    print("\n=== paired deltas vs C=4.0, min_df=2 (GroupKFold(5), official scorer) ===")
    best = (CONFIGS[0], 0.0, 0.0)
    for cfg in CONFIGS:
        if cfg == CONFIGS[0]:
            print(f"C={cfg[0]}, min_df={cfg[1]}: mean_total={np.mean(list(base.values())):.2f} (reference)")
            continue
        deltas = np.array([per_cfg[cfg][a] - base[a] for a in base])
        mean, se = float(deltas.mean()), float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
        sig = mean > 2 * se
        print(f"C={cfg[0]}, min_df={cfg[1]}: mean_delta={mean:+.2f}  SE={se:.2f}  significant(>2SE)={sig}")
        if sig and mean > best[1]:
            best = (cfg, mean, se)
    if best[1] > 0:
        print(f"\nADOPT: C={best[0][0]}, min_df={best[0][1]}")
    else:
        print("\nADOPT: none (keep C=4.0, min_df=2)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
