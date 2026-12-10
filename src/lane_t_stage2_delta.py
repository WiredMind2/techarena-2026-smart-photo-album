"""Measure the transformer column's paired delta in stage-2 (US-014 gate).

Requires eval_out/lane_t_oof_fold{0..4}.pkl (per-fold OOF transformer
scores).  For each fold: the held-out albums' stage-2 matrix is extended
with the transformer score column; stage-2 (HGB) is trained on
outer-train rows WITH their OOF transformer scores (fold-fitted, no
leakage), evaluated on held-out.  Paired Δ vs the shipped 28-column
stage-2 on the same folds.

Gate: adopt only if paired mean Δtotal > 2 SE and > +0.3, Δhl > 0 in >=4/5
folds.  Run AFTER the 5 OOF files exist:
  .venv/Scripts/python.exe -I src/lane_t_stage2_delta.py
"""

from __future__ import annotations

import glob
import pickle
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

HELD_OUT = 8


class _ExtendedPipe(sp.SolutionPipeline):
    """Pipe whose stage-2 matrix appends the transformer OOF score."""

    def __init__(self, base_pipe, tf_scores_by_row):
        self.__dict__.update(dict(base_pipe.__dict__))
        self._tf_by_row = tf_scores_by_row

    def _stage2_feature_matrix(self, ordered, cols, story_ids, photo_scores):
        base = sp.SolutionPipeline._stage2_feature_matrix(
            self, ordered, cols, story_ids, photo_scores)
        extra = np.array([self._tf_by_row.get(j, 0.0) for j in range(base.shape[0])],
                         dtype=float).reshape(-1, 1)
        return np.hstack([base, extra])


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    per_arm: dict[str, dict[str, float]] = {"base": {}, "T_ext": {}}
    hl_rows: dict[str, list[float]] = {a: [] for a in per_arm}
    for f, test_idx in enumerate(np.array_split(np.arange(n), 5)):
        oof_path = ROOT / "eval_out" / f"lane_t_oof_fold{f}.pkl"
        if not oof_path.is_file():
            raise SystemExit(f"missing {oof_path} — run the fold first")
        with open(oof_path, "rb") as fh:
            oof = pickle.load(fh)

        train_albums = [albums[i][1] for i in range(n) if i not in set(test_idx)]
        arts = fit_artifacts(train_albums)
        base_pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
        base_pipe.__dict__.update({
            "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
            "type_char_vectorizer": arts.get("type_char_vectorizer"),
            "boundary_vectorizer": arts["type_vectorizer"],
            "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
            "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
            "noise_model": arts["noise_model"], "prior_type": arts["prior"],
            "type_fallbacks_used": 0, "stage2_model": False, "burst_model": False,
            "boundary_model": False, "type_photo_vectorizer": None,
            "type_photo_model": None,
        })

        # OOF transformer scores per album row (ts-keyed, from the fine-tune)
        tf_by_album_row: dict[str, dict[int, float]] = {}
        ho_meta_by_album: dict[str, list[dict]] = {}
        ds_path = ROOT / "eval_out" / "burst_dataset.pkl"
        with open(ds_path, "rb") as fh:
            dataset = pickle.load(fh)
        dataset_sorted = sorted(dataset, key=lambda b: (b["album"], b["story"]))
        held_names = [Path(albums[i][0]).stem for i in test_idx]
        ho_bursts = [b for b in dataset_sorted if b["album"] in held_names]
        # walk the OOF meta in the same order the fine-tune consumed it
        ho_meta = oof["meta"]
        cursor = 0
        for b in ho_bursts:
            name = b["album"]
            rows = []
            for s in b["shots"]:
                rows.append((s["ts"], oof["scores"][cursor]))
                cursor += 1
            ts_to_score = {}
            album = albums[[i for i in test_idx if Path(albums[i][0]).stem == name][0]][1]
            cols_a = sp.resolve_columns(album)
            ts_list = album[cols_a["timestamp"]].tolist()
            for r, tsv in enumerate(ts_list):
                if tsv in dict(rows):
                    ts_to_score[r] = dict(rows)[tsv]
            tf_by_album_row[name] = ts_to_score

        for i in test_idx:
            p, album = albums[i]
            name = Path(p).stem

            # base arm: shipped stage-2 (no transformer column)
            base_pipe = sp.SolutionPipeline.__new__(sp.SolutionPipeline)
            base_pipe.__dict__.update(dict(base_pipe.__dict__)) if False else None
            base_pipe.__dict__.update({
                "type_vectorizer": arts["type_vectorizer"], "type_model": arts["type_model"],
                "type_char_vectorizer": arts.get("type_char_vectorizer"),
                "boundary_vectorizer": arts["type_vectorizer"],
                "count_model": arts["count_model"], "key_vectorizer": arts["key_vectorizer"],
                "key_ranker": arts["key_ranker"], "noise_vectorizer": arts["noise_vectorizer"],
                "noise_model": arts["noise_model"], "prior_type": arts["prior"],
                "type_fallbacks_used": 0, "stage2_model": False, "burst_model": False,
                "boundary_model": False, "type_photo_vectorizer": None,
                "type_photo_model": None,
            })
            pred = base_pipe.process_album(album[INPUT_COLUMNS].copy())
            s0 = score_album(pred, album)
            per_arm["base"][name] = 100 * s0["total"]
            hl_rows["base"].append(100 * s0["highlights"])

            # extended arm: stage-2 + transformer column (score per row via ts)
            ext_pipe = _ExtendedPipe(base_pipe, tf_by_album_row.get(name, {}))
            pred = ext_pipe.process_album(album[INPUT_COLUMNS].copy())
            s1 = score_album(pred, album)
            per_arm["T_ext"][name] = 100 * s1["total"]
            hl_rows["T_ext"].append(100 * s1["highlights"])
        print(f"fold {f}: done", flush=True)

    base = per_arm["base"]
    deltas = np.array([per_arm["T_ext"][a] - base[a] for a in base])
    mean = float(deltas.mean())
    se = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
    hl_pos = int(sum(1 for f in range(5)
                     if np.mean(hl_rows["T_ext"][f * 8:(f + 1) * 8])
                     > np.mean(hl_rows["base"][f * 8:(f + 1) * 8])))
    print(f"\nbase: mean_total={np.mean(list(base.values())):.2f}  "
          f"hl={np.mean(hl_rows['base']):.2f}")
    print(f"T_ext: paired delta={mean:+.2f}  SE={se:.2f}  >2SE={mean > 2 * se}  "
          f"hl={np.mean(hl_rows['T_ext']):.2f}  hl>0 folds={hl_pos}/5")
    print("ADOPT" if (mean > 2 * se and mean > 0.3 and hl_pos >= 4) else "KEEP base")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
