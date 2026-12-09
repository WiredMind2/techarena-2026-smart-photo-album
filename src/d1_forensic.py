"""D1 — headroom forensic diagnostic (Opus 100/100 plan, item 1).

Answers, on held-out folds (GroupKFold(5), official scorer):
1. Where do the missed true keys go? Buckets per true key:
     ranked_below_cut  stage-2 ranked it at/after the k_pred cut
     selection_rule    rank < k_pred but not picked (title-suppression artifact)
     noise_marked      photo (or its whole predicted story) was marked Noise
     unmatched_story   predicted story matched no true story (seg residual)
2. k_pred vs the matched true story's true key count (over/under-count).
3. Stage-1 probability shift: in-sample s_lr (training photos, in-sample
   ranker) vs held-out s_lr (serving regime) — quantifies the E2 mismatch.
4. One consistent per-metric decomposition (cat/seg/hl/total) for the
   current config, from this run alone.

Usage:  .venv/Scripts/python.exe -I src/d1_forensic.py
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
from official_scorer import score_album, INPUT_COLUMNS  # noqa: E402
from train_models import fit_artifacts, fit_stage2_model  # noqa: E402

NOISE = "Noise"


def main() -> int:
    paths = sorted(glob.glob(str(ROOT / "train" / "*.txt")))
    albums = [(p, pd.read_csv(p, sep="\t")) for p in paths]
    n = len(albums)

    buckets = {"ranked_below_cut": 0, "selection_rule": 0, "noise_marked": 0, "unmatched_story": 0}
    key_total = 0
    count_over = count_under = count_ok = 0
    in_sample_scores, heldout_scores = [], []
    metric_rows = []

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
        pipe.stage2_model = stage2

        # in-sample s_lr: stage-1 applied to its own training photos
        for df in train_albums[:8]:  # sample: 8 albums per fold is enough
            cols = sp.resolve_columns(df)
            sub_labels = df[cols["labels"]].tolist() if "labels" in cols else None
            texts = sp.key_photo_texts(df[cols["caption"]].tolist(), sub_labels)
            in_sample_scores.extend(
                pipe.key_ranker.predict_proba(pipe.key_vectorizer.transform(texts))[:, 1].tolist()
            )

        for i in test_idx:
            p, album = albums[i]
            pred = pipe.process_album(album[INPUT_COLUMNS].copy())
            s = score_album(pred, album)
            metric_rows.append({
                "cat": 100 * s["story_type"], "seg": 100 * s["segmentation"],
                "hl": 100 * s["highlights"], "total": 100 * s["total"],
            })

            true_keys = album["key_photo"].to_numpy(str)
            true_ids = album["story_id"].to_numpy(str)
            pred_ids = pred["story_id"].to_numpy(str)
            pred_keys = pred["key_photo"].to_numpy(str)

            # held-out s_lr (serving regime)
            cols = sp.resolve_columns(album)
            sub_labels = album[cols["labels"]].tolist() if "labels" in cols else None
            texts = sp.key_photo_texts(album[cols["caption"]].tolist(), sub_labels)
            s1_scores = pipe.key_ranker.predict_proba(pipe.key_vectorizer.transform(texts))[:, 1]
            heldout_scores.extend(s1_scores.tolist())
            titles = [str(sp.parse_caption(c).get("<TITLE>", "")) if isinstance(c, str) else ""
                      for c in album[cols["caption"]].tolist()]

            # stage-2 scores per photo (serving path); process_album preserves
            # input order, so these align with pred_ids/album rows.
            s2_scores = pipe._stage2_scores(album[INPUT_COLUMNS], cols, pred_ids, s1_scores)
            if s2_scores is None:
                continue

            # story match (Hungarian on IoU)
            true_sets = {s2: set(np.flatnonzero(true_ids == s2)) for s2 in np.unique(true_ids) if s2 != NOISE}
            pred_sets = {s2: set(np.flatnonzero(pred_ids == s2)) for s2 in np.unique(pred_ids) if s2 != NOISE}
            match = {}
            if true_sets and pred_sets:
                names_t, names_p = list(true_sets), list(pred_sets)
                iou = np.zeros((len(names_t), len(names_p)))
                for a, ts in enumerate(true_sets.values()):
                    for b, ps in enumerate(pred_sets.values()):
                        inter = len(ts & ps)
                        if inter:
                            iou[a, b] = inter / len(ts | ps)
                rows_i, cols_i = linear_sum_assignment(-iou)
                for r, c in zip(rows_i, cols_i):
                    match[names_t[r]] = names_p[c]
            true_to_pred = match
            pred_to_true = {v: k for k, v in match.items()}

            # per-story k_pred and matched true counts
            k_pred = {}
            for p_sid, pset in pred_sets.items():
                size = len(pset)
                kk = pipe.count_model.predict([[np.log1p(size)]])[0]
                k_pred[p_sid] = int(np.clip(np.rint(kk * sp.DEFAULTS["key_count_mult"]), 1, sp.DEFAULTS["key_max"]))
            for t_sid, p_sid in true_to_pred.items():
                tc = int((true_keys[np.array(sorted(true_sets[t_sid]))] == "Y").sum())
                if p_sid in k_pred:
                    if k_pred[p_sid] > tc:
                        count_over += 1
                    elif k_pred[p_sid] < tc:
                        count_under += 1
                    else:
                        count_ok += 1

            # per-story stage-2 ranks
            story_ranks: dict[str, list[int]] = {}
            for p_sid, pset in pred_sets.items():
                order = sorted(pset, key=lambda j: -s2_scores[j])
                story_ranks[p_sid] = {j: r for r, j in enumerate(order)}

            # bucket every TRUE key
            for j in np.flatnonzero(true_keys == "Y"):
                key_total += 1
                p_sid = pred_ids[j]
                if p_sid == NOISE:
                    buckets["noise_marked"] += 1
                    continue
                t_sid = pred_to_true.get(p_sid)
                if t_sid is None:
                    buckets["unmatched_story"] += 1
                    continue
                rank = story_ranks[p_sid].get(j, sp.DEFAULTS["key_max"] + 10**6)
                if pred_keys[j] == "Y":
                    continue  # correctly picked
                if rank < k_pred.get(p_sid, 0):
                    buckets["selection_rule"] += 1
                else:
                    buckets["ranked_below_cut"] += 1
        print(f"fold {f}: done", flush=True)

    print("\n=== D1 forensic: where the missed true keys went ===")
    print(f"true keys in matched/alb: {key_total}")
    for k, v in buckets.items():
        print(f"  {k}: {v} ({100 * v / max(key_total, 1):.1f}%)")

    print("\n=== k_pred vs matched true key count (per matched story) ===")
    print(f"  over: {count_over}  under: {count_under}  exact: {count_ok}")

    print("\n=== stage-1 probability shift (E2 mismatch) ===")
    print(f"  in-sample s_lr: mean={np.mean(in_sample_scores):.3f}  p90={np.quantile(in_sample_scores, 0.9):.3f}")
    print(f"  held-out  s_lr: mean={np.mean(heldout_scores):.3f}  p90={np.quantile(heldout_scores, 0.9):.3f}")

    print("\n=== consistent per-metric decomposition (current config, held-out) ===")
    for k in ("cat", "seg", "hl", "total"):
        vals = [r[k] for r in metric_rows]
        print(f"  {k}: mean={np.mean(vals):.2f}  std={np.std(vals):.2f}")
    print("  weighted sum check:",
          round(0.3 * np.mean([r["cat"] for r in metric_rows])
                + 0.3 * np.mean([r["seg"] for r in metric_rows])
                + 0.4 * np.mean([r["hl"] for r in metric_rows]), 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
