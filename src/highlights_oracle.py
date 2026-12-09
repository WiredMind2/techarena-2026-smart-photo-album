"""Headroom decomposition for the highlights term (Opus item 0).

Per held-out album, compute the official highlights term under oracles that
replace one pipeline component with truth at a time:

  current     our grouping + count-model counts + ranker selection
  O_seg       TRUE grouping, our counts (on true sizes) + ranker selection
  O_counts    our grouping, TRUE counts of matched true stories, ranker
  O_truth     our grouping, TRUE counts and TRUE keys within matched stories

Differences vs current attribute the lost highlights points.  Matching of
predicted↔true stories: Hungarian on IoU (same as the official scorer).

Usage:  .venv/Scripts/python.exe -I src/highlights_oracle.py
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import solution_pipeline as sp  # noqa: E402
from official_scorer import INPUT_COLUMNS  # noqa: E402
from train_models import fit_artifacts  # noqa: E402

NOISE = "Noise"


def hl_score(true_keys: np.ndarray, pred_keys: np.ndarray) -> float:
    t, p = true_keys == "Y", pred_keys == "Y"
    denom = int(t.sum() + p.sum())
    return 1.0 if denom == 0 else 2 * int((t & p).sum()) / denom


def match_stories(true_ids: np.ndarray, pred_ids: np.ndarray) -> dict[str, str]:
    """Hungarian one-to-one match of true story id -> predicted story id."""
    true_sets = {s: set(np.flatnonzero(true_ids == s)) for s in np.unique(true_ids) if s != NOISE}
    pred_sets = {s: set(np.flatnonzero(pred_ids == s)) for s in np.unique(pred_ids) if s != NOISE}
    if not true_sets or not pred_sets:
        return {}
    names_t = list(true_sets)
    names_p = list(pred_sets)
    iou = np.zeros((len(names_t), len(names_p)))
    for i, ts in enumerate(true_sets.values()):
        for j, ps in enumerate(pred_sets.values()):
            inter = len(ts & ps)
            if inter:
                iou[i, j] = inter / len(ts | ps)
    rows, cols = linear_sum_assignment(-iou)
    return {names_t[r]: names_p[c] for r, c in zip(rows, cols) if iou[r, c] > 0}


def select_keys(grouping: dict[str, list[int]], counts: dict[str, int],
                titles: list[str], scores: np.ndarray,
                true_keys: np.ndarray | None = None) -> np.ndarray:
    """The shipped selection (per-story ranker + suppression); when
    ``true_keys`` is given, pick the story's TRUE keys instead (truth oracle)."""
    flags = np.full(len(scores), "-", dtype=object)
    for sid, positions in grouping.items():
        k = max(1, min(counts.get(sid, 1), len(positions)))
        if true_keys is not None:
            true_pos = [p for p in positions if true_keys[p] == "Y"]
            for p in true_pos[: max(k, 1)]:
                flags[p] = "Y"
            continue
        picked = sp._pick_story_keys(positions, [""] * len(scores),
                                     titles, scores, k)
        for p in picked:
            flags[p] = "Y"
    return flags


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    results = {k: [] for k in ("current", "O_seg", "O_counts", "O_truth")}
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
        for i in test_idx:
            p, album = albums[i]
            pred = pipe.process_album(album[INPUT_COLUMNS].copy())

            # Recompute the pipeline's per-photo scores for oracle selection.
            cols = sp.resolve_columns(album)
            raw = pred[cols["caption"]].tolist()
            labels = pred[cols["labels"]].tolist() if "labels" in cols else None
            texts = sp.key_photo_texts(raw, labels)
            titles = [str(sp.parse_caption(c).get("<TITLE>", "")) if isinstance(c, str) else ""
                      for c in raw]
            scores = pipe.key_ranker.predict_proba(pipe.key_vectorizer.transform(texts))[:, 1]

            true_keys = album["key_photo"].to_numpy(str)
            true_ids = album["story_id"].to_numpy(str)
            pred_ids = pred["story_id"].to_numpy(str)
            match = match_stories(true_ids, pred_ids)

            pred_grouping: dict[str, list[int]] = {}
            for j, sid in enumerate(pred_ids):
                if sid != NOISE:
                    pred_grouping.setdefault(sid, []).append(j)
            true_grouping: dict[str, list[int]] = {}
            for j, sid in enumerate(true_ids):
                if sid != NOISE:
                    true_grouping.setdefault(sid, []).append(j)

            # counts: count model on a grouping's sizes
            def counts_for(grouping):
                out = {}
                for sid, pos in grouping.items():
                    size = len(pos)
                    k = max(1, min(sp.DEFAULTS["key_max"],
                                   int(round(float(pipe.count_model.predict(
                                       [[np.log1p(size)]] )[0])))))
                    out[sid] = min(k, size)
                return out

            # true key counts per story
            true_counts = {sid: int((album.loc[album["story_id"] == sid, "key_photo"] == "Y").sum())
                           for sid in true_grouping}

            # current
            flags = select_keys(pred_grouping, counts_for(pred_grouping), titles, scores)
            results["current"].append(hl_score(true_keys, flags))

            # O_seg: true grouping, count-model counts on true sizes
            flags = select_keys(true_grouping, counts_for(true_grouping), titles, scores)
            results["O_seg"].append(hl_score(true_keys, flags))

            # O_counts: predicted grouping, matched TRUE counts (unmatched keep model)
            counts = counts_for(pred_grouping)
            for t_sid, p_sid in match.items():
                if p_sid in counts and t_sid in true_counts:
                    counts[p_sid] = min(true_counts[t_sid], len(pred_grouping[p_sid]))
            flags = select_keys(pred_grouping, counts, titles, scores)
            results["O_counts"].append(hl_score(true_keys, flags))

            # O_truth: predicted grouping, TRUE counts + TRUE keys (matched stories)
            flags = select_keys(pred_grouping, counts, titles, scores, true_keys=true_keys)
            results["O_truth"].append(hl_score(true_keys, flags))
        print(f"fold {f}: done", flush=True)

    print("\n=== highlights headroom decomposition (mean over 40 albums) ===")
    cur = np.mean(results["current"])
    for k, vals in results.items():
        print(f"{k:10s}: {np.mean(vals):.2f}")
    print(f"\nlost points vs truth: {100 - np.mean(results['O_truth']):.2f}")
    print(f"  segmentation share (O_seg - current): {np.mean(results['O_seg']) - cur:+.2f}")
    print(f"  count share (O_counts - current):     {np.mean(results['O_counts']) - cur:+.2f}")
    print(f"  residual (O_truth - O_counts):        {np.mean(results['O_truth']) - np.mean(results['O_counts']):+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
