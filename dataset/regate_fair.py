"""The FAIR structure-model re-gate: fold-fitted, held-out kit albums.

The in-sample re-gate (regate_structure_models.py, -6.15) is confounded:
kit-only models memorize the kit albums they were fitted on, while the
corpus models' kit share is diluted to ~9%.  This version refits BOTH model
sets per GroupKFold fold (kit-only = the fold's 32 kit albums; corpus = the
32 kit + the full corpus) and evaluates both on the 8 HELD-OUT kit albums —
genuinely unseen for both.  Paired per-album deltas over 5 folds.

Acceptance: paired mean dTotal > 2 SE (the corpus models must HELP on
held-out kit albums to justify a submission slot; the transfer rule makes
a mere non-degradation worthless).

Usage:  .venv/Scripts/python.exe -I -u dataset/regate_fair.py
Writes: eval_out/regate_fair.txt
"""

from __future__ import annotations

import glob
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import score_album, INPUT_COLUMNS  # noqa: E402
from train_models import (  # noqa: E402
    fit_boundary_model, fit_count_model, fit_noise_model, fit_type_model,
)


def fit_structure_set(albums: list[pd.DataFrame]) -> dict:
    out: dict = {}
    out["noise_vectorizer"], out["noise_model"] = fit_noise_model(albums)
    out["count_model"] = fit_count_model(albums, noise_vectorizer=out["noise_vectorizer"],
                                         noise_model=out["noise_model"])
    out["type_vectorizer"], out["type_model"], out["prior_type"] = fit_type_model(albums)
    out["boundary_model"] = fit_boundary_model(albums, out["type_vectorizer"])
    return out


def make_pipe(artifacts: dict) -> sp.SolutionPipeline:
    pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
    pipe.__dict__.update({
        "type_vectorizer": None, "type_model": None,
        "type_char_vectorizer": None, "prior_type": None,
        "count_model": None, "key_vectorizer": None, "key_ranker": None,
        "noise_vectorizer": None, "noise_model": None,
        "boundary_model": False, "boundary_vectorizer": None,
        "type_photo_vectorizer": None, "type_photo_model": None,
        "stage2_model": False, "burst_model": False,
        "type_fallbacks_used": 0, "_tf_state_cached": False,
    })
    pipe.__dict__.update(artifacts)
    if pipe.__dict__.get("type_vectorizer") is not None:
        pipe.__dict__["boundary_vectorizer"] = pipe.__dict__["type_vectorizer"]
    return pipe


def main() -> int:
    kit_paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    kit_albums = [(Path(p).stem, pd.read_csv(p, sep="\t")) for p in kit_paths]
    names = [s for s, _ in kit_albums]
    df_by = dict(kit_albums)
    corpus = []
    for _, df in [(Path(p).stem, pd.read_csv(p, sep="\t"))
                  for p in sorted(glob.glob(str(ROOT / "data" / "corpus" / "skeletons" / "*.tsv")))]:
        if "story_type" not in df.columns:
            df["story_type"] = df.groupby("story_id")["Labels"].transform("first")
        if "key_photo" not in df.columns:
            df["key_photo"] = "-"
        corpus.append(df)

    folds = [names[i:i + 8] for i in range(0, 40, 8)]
    lines: list[str] = []
    deltas: list[float] = []
    for f, held in enumerate(folds):
        t0 = time.time()
        train_kit = [df_by[s] for s in names if s not in held]
        kit_art = fit_structure_set(train_kit)
        corpus_art = fit_structure_set(train_kit + corpus)
        for s in held:
            work = df_by[s][INPUT_COLUMNS].copy()
            s_k = score_album(make_pipe(kit_art).process_album(work), df_by[s])
            s_c = score_album(make_pipe(corpus_art).process_album(work), df_by[s])
            d = 100 * (s_c["total"] - s_k["total"])
            deltas.append(d)
            lines.append(f"{s}: kit-only {100 * s_k['total']:.2f} vs "
                         f"kit+corpus {100 * s_c['total']:.2f} (d={d:+.2f})")
        lines.append(f"fold {f}: done in {time.time() - t0:.0f}s")
        print(lines[-1], flush=True)
        with open(ROOT / "eval_out" / "regate_fair.txt", "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    arr = np.array(deltas)
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / np.sqrt(len(arr)))
    verdict = ("ADOPT (helps held-out)" if (mean > 2 * se and mean > 0.3)
               else ("non-degrading" if mean >= -0.3 else "DEGRADING"))
    lines.insert(0, f"paired dTotal: mean {mean:+.3f} SE {se:.3f} -> {verdict}")
    lines.insert(1, f"albums: {len(arr)}")
    with open(ROOT / "eval_out" / "regate_fair.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(lines[0], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
