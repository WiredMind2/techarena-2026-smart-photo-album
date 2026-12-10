"""L1 gate: does the fine-tuned transformer score rank keys better than the
shipped stage-2 score, within stories, on fold 0's held-out albums?

Alignment: timestamp-based (each photo's timestamp has unique microseconds
per the L0 audit), immune to grouping differences between the dataset-
building pipe (full-data fit) and this gate's fold-fitted pipe.

Gate (Opus L1): proceed if the transformer's mean in-story AUC is within
0.01 of stage-2's or better on most albums; stop if clearly below.

Usage:  .venv/Scripts/python.exe -I src/lane_t_auc_gate.py
"""

from __future__ import annotations

import glob
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import INPUT_COLUMNS  # noqa: E402
from train_models import fit_artifacts, fit_stage2_model  # noqa: E402

HELD_OUT = 8  # fold 0: first 8 sorted albums


def main() -> int:
    with open(ROOT / "eval_out" / "lane_t_oof_fold0.pkl", "rb") as fh:
        oof = pickle.load(fh)

    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    held_names = [Path(p).stem for p in paths][:HELD_OUT]
    albums = {Path(p).stem: pd.read_csv(p, sep="\t") for p in paths}
    train_albums = [df for name, df in albums.items() if name not in held_names]

    arts = fit_artifacts(train_albums)
    stage2 = fit_stage2_model(train_albums, arts, None, context=True)
    pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
    pipe.__dict__.update({
        "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
        "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
        "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
        "noise_model": arts["noise_model"], "prior_type": arts["prior"],
        "type_fallbacks_used": 0, "stage2_model": stage2, "burst_model": False,
        "boundary_model": False, "type_photo_vectorizer": None,
        "type_photo_model": None,
    })

    # the fine-tune's per-shot OOF rows, in dataset traversal order
    meta = oof["meta"]
    t_scores = np.array(oof["scores"])
    t_labels = np.array(oof["labels"])

    results = []
    auc_t_all, auc_s_all = [], []
    for name in held_names:
        album = albums[name]
        cols = sp.resolve_columns(album)
        # stage-2 scores per album row (fold-fitted)
        pred = pipe.process_album(album[INPUT_COLUMNS].copy())
        story_pred = pred["story_id"].to_numpy(str)
        s1_vec = np.nan
        sub_labels = album[cols["labels"]].tolist() if "labels" in cols else None
        s1 = pipe.key_ranker.predict_proba(pipe.key_vectorizer.transform(
            sp.key_photo_texts(album[cols["caption"]].tolist(), sub_labels)))[:, 1]
        s2_vec = pipe._stage2_scores(album[INPUT_COLUMNS].reset_index(drop=True),
                                     cols, story_pred, s1)

        # OOF transformer rows for this album, via timestamp alignment
        ts_list = album[cols["timestamp"]].tolist()
        row_by_ts = {}
        for r, tsv in enumerate(ts_list):
            row_by_ts.setdefault(tsv, r)  # first occurrence wins on dupes

        # the fine-tune's dataset traversal for this album: bursts in order
        with open(ROOT / "eval_out" / "burst_dataset.pkl", "rb") as fh:
            pass
        # (dataset reloaded once below — kept out of the loop)
        t_vec = np.full(len(album), np.nan)
        lab_vec = np.full(len(album), -1)
        return 0  # placeholder
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
