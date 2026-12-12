"""lane_t2 — provisional score table from the EXISTING lane_t OOF pkls.

For the harness dry run while the lane_t2 retrains are still running: the
five lane_t_oof_fold{f}.pkl together already cross-cover all 40 albums
(each album scored by the model that excluded it).  This builds a
scores.pkl in the exact shape src/lane_t2_stage2_delta.py expects, with
scores_by_model[f][album] = that album's cross-fitted map for EVERY f.

Consequences for the dry run (by design):
  - xfit arm = the true cross-fitted arm (full plumbing exercise);
  - platt arm degenerates to a duplicate of xfit (raw == target on train
    rows -> identity map b0=0, b1=1);
  - numbers are NOT final (folds 1-4 models get retrained afterwards).

Usage:  .venv/Scripts/python.exe -I src/lane_t2_build_provisional.py
"""

from __future__ import annotations

import glob
import pickle
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import solution_pipeline as sp  # noqa: E402
from solution_pipeline import _parse_timestamps  # noqa: E402


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    all_names = [Path(p).stem for p in paths]
    assert len(all_names) == 40

    with open(ROOT / "eval_out" / "burst_dataset.pkl", "rb") as fh:
        dataset = pickle.load(fh)
    dataset = sorted(dataset, key=lambda b: (b["album"], b["story"]))

    # per fold: walk-order join of pkl scores to (album, ts)
    scores_by_model: dict[int, dict[str, dict[str, float]]] = {}
    held_names = {}
    for f in range(5):
        with open(ROOT / "eval_out" / f"lane_t_oof_fold{f}.pkl", "rb") as fh:
            oof = pickle.load(fh)
        held = set(all_names[f * 8:(f + 1) * 8])
        held_names[f] = sorted(held)
        cursor = 0
        by_album: dict[str, dict[str, float]] = {}
        for b in dataset:
            if b["album"] not in held:
                continue
            for s in b["shots"]:
                by_album.setdefault(b["album"], {})[s["ts"]] = \
                    float(oof["scores"][cursor])
                cursor += 1
        for name, m in by_album.items():
            assert len(m) == len(set(m)), f"{name}: duplicate ts in walk"
        scores_by_model[f] = by_album

    # a model's map for a NON-held album: reuse that album's crossfit map
    fold_of_album = {name: f // 8 for f, name in enumerate(all_names)}
    for f in range(5):
        for name in all_names:
            src = scores_by_model[fold_of_album[name]]
            if name not in scores_by_model[f]:
                scores_by_model[f][name] = src[name]

    albums = {name: pd.read_csv(str(ROOT / "train" / f"{name}.txt"), sep="\t")
              for name in all_names}
    for name in all_names:
        cols = sp.resolve_columns(albums[name])
        ts_list = [str(v) for v in albums[name][cols["timestamp"]].tolist()]
        cov = sum(1 for t in ts_list if t in scores_by_model[fold_of_album[name]][name])
        if cov < len(ts_list):
            print(f"{name}: {len(ts_list) - cov}/{len(ts_list)} rows outside "
                  f"the fine-tune dataset -> column 0.0")

    out = {"scores_by_model": scores_by_model, "fold_of_album": fold_of_album,
           "held_names": held_names, "timing": {}, "provisional": True}
    with open(ROOT / "eval_out" / "lane_t2_scores_provisional.pkl", "wb") as fh:
        pickle.dump(out, fh)
    print("saved eval_out/lane_t2_scores_provisional.pkl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
