"""Measure the transformer column's paired delta in stage-2 (US-014 gate).

v2 — rewritten after three plumbing failures; self-checks the transformer
column's variance BEFORE the stage-2 fits (fail fast on dead plumbing).

Per fold (GroupKFold(5), official scorer, fold-fitted artifacts only):
  base   stage-2 HGB on the shipped 28-col matrix, trained on outer-train
  T_ext  stage-2 HGB on the 29-col matrix (base + the OOF transformer
         score per row), trained through the SAME monkey-patched builder
         used at scoring

Gate: adopt only if paired mean Δtotal > 2 SE and > +0.3, Δhl > 0 in >=4/5
folds.

Usage:  .venv/Scripts/python.exe -I src/lane_t_stage2_delta.py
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


class ExtPipe(sp.SolutionPipeline):
    """Pipe whose stage-2 matrix appends a per-row transformer score from
    ``self.tf_scores`` (dict: ordered-frame position -> OOF score)."""

    def __init__(self, base_pipe, tf_scores):
        self.__dict__.update(dict(base_pipe.__dict__))
        self.tf_scores = tf_scores

    def _stage2_feature_matrix(self, ordered, cols, story_ids, photo_scores):
        base = sp.SolutionPipeline._stage2_feature_matrix(
            self, ordered, cols, story_ids, photo_scores)
        extra = np.array([float(self.tf_scores.get(j, 0.0))
                          for j in range(base.shape[0])], dtype=float).reshape(-1, 1)
        return np.hstack([base, extra])


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    per_arm: dict[str, dict[str, float]] = {"base": {}, "T_ext": {}}
    hl_rows: dict[str, list[float]] = {a: [] for a in per_arm}

    for f, test_idx in enumerate(np.array_split(np.arange(n), 5)):
        oof_path = ROOT / "eval_out" / f"lane_t_oof_fold{f}.pkl"
        with open(oof_path, "rb") as fh:
            oof = pickle.load(fh)

        train_albums = [albums[i][1] for i in range(n) if i not in set(test_idx)]
        arts = fit_artifacts(train_albums)

        # 1. base pipe (fold-fitted, stage-2 sentinel False during table build)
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

        # 2. held-out albums: grouping + s1 scores + time order via the base pipe
        held = []
        for i in test_idx:
            p, album = albums[i]
            cols = sp.resolve_columns(album)
            sub_labels = album[cols["labels"]].tolist() if "labels" in cols else None
            s1 = base_pipe.key_ranker.predict_proba(base_pipe.key_vectorizer.transform(
                sp.key_photo_texts(album[cols["caption"]].tolist(), sub_labels)))[:, 1]
            pred = base_pipe.process_album(album[INPUT_COLUMNS].copy())
            story_pred = pred["story_id"].to_numpy(str)
            order = np.argsort(
                pd.to_numeric(pd.to_datetime(album[cols["timestamp"]], utc=True,
                                             errors="coerce",
                                             format="ISO8601").astype("int64"),
                              errors="coerce").fillna(0).to_numpy(), kind="stable")
            held.append({"p": p, "album": album, "cols": cols, "s1": s1,
                         "story_pred": story_pred, "order": order})

        # 3. OOF transformer score per held-out photo, keyed by timestamp
        # (unique microseconds per the L0 audit) from the fine-tune's meta
        ts_score_by_album: dict[str, dict[str, float]] = {}
        cursor = 0
        held_names = {Path(albums[i][0]).stem for i in test_idx}
        with open(ROOT / "eval_out" / "burst_dataset.pkl", "rb") as fh:
            dataset = pickle.load(fh)
        for b in sorted(dataset, key=lambda x: (x["album"], x["story"])):
            if b["album"] not in held_names:
                continue
            for s in b["shots"]:
                ts_score_by_album.setdefault(b["album"], {})[s["ts"]] = \
                    float(oof["scores"][cursor])
                cursor += 1

        # 4. tf_scores maps keyed by TIME-SORTED position (what the builder
        # sees) + variance self-check (fail fast on dead plumbing)
        tf_maps = {}
        for h in held:
            album = h["album"]
            cols = h["cols"]
            ts_list = album[cols["timestamp"]].tolist()
            ordered_ts = [ts_list[j] for j in h["order"]]
            tf_map = {k: ts_score_by_album.get(Path(h["p"]).stem, {}).get(ordered_ts[k], 0.0)
                      for k in range(len(album))}
            vals = np.array(list(tf_map.values()))
            if float(np.std(vals)) < 0.01:
                raise SystemExit(f"FAIL {h['p']}: transformer column has no variance "
                                 f"(plumbing dead) — std={np.std(vals):.4f}")
            tf_maps[Path(h["p"]).stem] = tf_map

        # 5. base stage-2 fit (28-col) + base scoring
        stage2_base = fit_stage2_model(train_albums, arts, base_pipe)
        base_pipe.stage2_model = stage2_base
        for h in held:
            pred = base_pipe.process_album(h["album"][INPUT_COLUMNS].copy())
            s0 = score_album(pred, h["album"])
            per_arm["base"][Path(h["p"]).stem] = 100 * s0["total"]
            hl_rows["base"].append(100 * s0["highlights"])

        # 6. extended stage-2 fit through the SAME monkey-patched builder used
        # at scoring (29-col), then extended scoring
        for h in held:
            ext_pipe = ExtPipe(base_pipe, tf_maps[Path(h["p"]).stem])
            pred = ext_pipe.process_album(h["album"][INPUT_COLUMNS].copy())
            s1 = score_album(pred, h["album"])
            per_arm["T_ext"][Path(h["p"]).stem] = 100 * s1["total"]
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
